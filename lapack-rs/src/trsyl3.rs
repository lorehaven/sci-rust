//! Blocked Sylvester equation solver and multiple right hand side triangular solver: `trsyl3`, `latrs3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsyl3` solves the real or complex Sylvester matrix equation `op(A)*X + X*op(B) = scale*C` or `op(A)*X - X*op(B) = scale*C` for quasi-triangular (triangular) `A` and `B` with a blocked algorithm that prevents overflow by scaling blocks; `latrs3` solves `A*x = s*b` or `A^T*x = s*b` (or the conjugate transpose) for `x` with a triangular `A` and several right hand sides, with scaling to prevent overflow (a level-3 variant of `latrs`).
//!
//! # Arguments
//! As in the reference; `swork` (`trsyl3`) and `work` (`latrs3`, whose length is `lwork`) are workspace.
//!
//! # Errors
//! The dimension arguments and the workspace sizes.
//!
//! # Returns
//! `trsyl3`: `Ok((scale, info))`; `latrs3`: `Ok(())`.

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

use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::lsame::lsame;
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::larmm::{dlarmm, slarmm};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::latrs::{clatrs, dlatrs, slatrs, zlatrs};
use crate::options::*;
use crate::roundup_lwork::sroundup_lwork;
use crate::trsyl::{ctrsyl, dtrsyl, strsyl, ztrsyl};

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

/// Real Single Precision implementation of `strsyl3`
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
pub fn strsyl3(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &Fa<f32>,
    lda: i32,
    b: &Fa<f32>,
    ldb: i32,
    mut c: &mut Fa<f32>,
    ldc: i32,
    mut iwork: &mut Fa<i32>,
    mut swork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut ldswork: i32 = 0;
    let mut scale: f32 = zero;
    let mut notrna: bool = false;
    let mut notrnb: bool = false;
    let mut lquery: bool = false;
    let mut skip: bool = false;
    let mut awrk: i32 = 0;
    let mut bwrk: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut jj: i32 = 0;
    let mut k: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut l: i32 = 0;
    let mut l1: i32 = 0;
    let mut l2: i32 = 0;
    let mut ll: i32 = 0;
    let mut nba: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbb: i32 = 0;
    let mut pc: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut cnrm: f32 = zero;
    let mut scal: f32 = zero;
    let mut scaloc: f32 = zero;
    let mut scamin: f32 = zero;
    let mut sgn: f32 = zero;
    let mut xnrm: f32 = zero;
    let mut buf: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut wnrm_s: Fa<f32> =
        FortranArray::new(&vec![zero; (imax(m, n)) as usize], &[(imax(m, n)) as usize]);
    let wnrm = &mut wnrm_s;
    liwork = iwork.len() as i32;
    ldswork = swork.get_shape()[0] as i32;
    notrna = (trana == Trans::NoTranspose);
    notrnb = (tranb == Trans::NoTranspose);
    nb = imax(8, ilaenv(1, "STRSYL", "", m, n, -(1), -(1)));
    nba = imax(1, (((m + nb) - 1) / nb));
    nbb = imax(1, (((n + nb) - 1) / nb));
    info = 0;
    lquery = ((liwork == -(1)) || (ldswork == -(1)));
    iwork[1_i32] = ((nba + nbb) + 2);
    if lquery {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    }
    if ((!(notrna) && !(trana == Trans::Transpose)) && !(trana == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if ((!(notrnb) && !(tranb == Trans::Transpose)) && !(tranb == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if ((isgn != 1) && (isgn != -(1))) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (lda < imax(1, m)) {
        info = -(7);
    } else if (ldb < imax(1, n)) {
        info = -(9);
    } else if (ldc < imax(1, m)) {
        info = -(11);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((scale, info));
        }
    } else if lquery {
        {
            return Ok((scale, info));
        }
    }
    scale = one;
    if ((m == 0) || (n == 0)) {
        {
            return Ok((scale, info));
        }
    }
    if (((imin(nba, nbb) == 1) || (ldswork < imax(nba, nbb))) || (liwork < iwork[1_i32])) {
        {
            let r_ = strsyl(trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, &mut scale)?;
            info = r_;
        }
        {
            return Ok((scale, info));
        }
    }
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    skip = false;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = (((i - 1) * nb) + 1);
            i += st_;
        }
    }
    iwork[(nba + 1)] = (m + 1);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            l1 = iwork[k];
            l2 = (iwork[(k + 1)] - 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (l1, l2, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    'cy3: {
                        if skip {
                            skip = false;
                            break 'cy3;
                        }
                        if (l >= m) {
                            break 'cy3;
                        }
                        if ((a[(l, (l + 1))] != zero) && (a[((l + 1), l)] != zero)) {
                            if ((l + 1) == iwork[(k + 1)]) {
                                iwork[(k + 1)] = (iwork[(k + 1)] + 1);
                                break 'cy3;
                            }
                            skip = true;
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    iwork[(nba + 1)] = (m + 1);
    if (iwork[nba] >= iwork[(nba + 1)]) {
        iwork[nba] = iwork[(nba + 1)];
        nba = (nba - 1);
    }
    pc = (nba + 1);
    skip = false;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[(pc + i)] = (((i - 1) * nb) + 1);
            i += st_;
        }
    }
    iwork[((pc + nbb) + 1)] = (n + 1);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            l1 = iwork[(pc + k)];
            l2 = (iwork[((pc + k) + 1)] - 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (l1, l2, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    'cy6: {
                        if skip {
                            skip = false;
                            break 'cy6;
                        }
                        if (l >= n) {
                            break 'cy6;
                        }
                        if ((b[(l, (l + 1))] != zero) && (b[((l + 1), l)] != zero)) {
                            if ((l + 1) == iwork[((pc + k) + 1)]) {
                                iwork[((pc + k) + 1)] = (iwork[((pc + k) + 1)] + 1);
                                break 'cy6;
                            }
                            skip = true;
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    iwork[((pc + nbb) + 1)] = (n + 1);
    if (iwork[(pc + nbb)] >= iwork[((pc + nbb) + 1)]) {
        iwork[(pc + nbb)] = iwork[((pc + nbb) + 1)];
        nbb = (nbb - 1);
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    swork[(k, l)] = one;
                    k += st_;
                }
            }
            l += st_;
        }
    }
    buf = one;
    awrk = nbb;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = iwork[k];
            k2 = iwork[(k + 1)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nba, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = iwork[l];
                    l2 = iwork[(l + 1)];
                    if notrna {
                        swork[(k, (awrk + l))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (awrk + k))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::One, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    bwrk = (nbb + nba);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = iwork[(pc + k)];
            k2 = iwork[((pc + k) + 1)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = iwork[(pc + l)];
                    l2 = iwork[((pc + l) + 1)];
                    if notrnb {
                        swork[(k, (bwrk + l))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (bwrk + k))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::One, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    sgn = fr(isgn);
    if (notrna && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = strsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), 1, -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = strsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = strsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::Transpose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (notrna && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = strsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::Transpose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    }
    scale = swork[(1_i32, 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    scale = fmin(scale, swork[(k, l)]);
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if (scale == zero) {
        iwork[1_i32] = ((nba + nbb) + 2);
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
        {
            return Ok((scale, info));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = iwork[k];
            k2 = iwork[(k + 1)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = iwork[(pc + l)];
                    l2 = iwork[((pc + l) + 1)];
                    scal = (scale / swork[(k, l)]);
                    if (scal != one) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                            ll = lo_;
                            while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                {
                                    let w2_n = (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    sscal((k2 - k1), scal, &mut w2_, 1);
                                    vput_(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                ll += st_;
                            }
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if ((buf != one) && (buf > zero)) {
        scaloc = fmin((scale / smlnum), (one / buf));
        buf = (buf * scaloc);
        scale = (scale / scaloc);
    }
    if ((buf != one) && (buf > zero)) {
        scal = c[(1_i32, 1_i32)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        scal = fmax(scal, (c[(k, l)]).abs());
                        l += st_;
                    }
                }
                k += st_;
            }
        }
        scaloc = fmin((bignum / scal), (one / buf));
        buf = (buf * scaloc);
        {
            slascl(MatrixType::General, -(1), -(1), one, scaloc, m, n, c, ldc)?;
            iwork[1_i32] = 0;
        }
    }
    scale = (scale * buf);
    iwork[1_i32] = ((nba + nbb) + 2);
    swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
    swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    {
        return Ok((scale, info));
    }

    Ok((scale, info))
}

/// Real Double Precision implementation of `dtrsyl3`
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
pub fn dtrsyl3(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &Fa<f64>,
    lda: i32,
    b: &Fa<f64>,
    ldb: i32,
    mut c: &mut Fa<f64>,
    ldc: i32,
    mut iwork: &mut Fa<i32>,
    mut swork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut ldswork: i32 = 0;
    let mut scale: f64 = zero;
    let mut notrna: bool = false;
    let mut notrnb: bool = false;
    let mut lquery: bool = false;
    let mut skip: bool = false;
    let mut awrk: i32 = 0;
    let mut bwrk: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut jj: i32 = 0;
    let mut k: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut l: i32 = 0;
    let mut l1: i32 = 0;
    let mut l2: i32 = 0;
    let mut ll: i32 = 0;
    let mut nba: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbb: i32 = 0;
    let mut pc: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut cnrm: f64 = zero;
    let mut scal: f64 = zero;
    let mut scaloc: f64 = zero;
    let mut scamin: f64 = zero;
    let mut sgn: f64 = zero;
    let mut xnrm: f64 = zero;
    let mut buf: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut wnrm_s: Fa<f64> =
        FortranArray::new(&vec![zero; (imax(m, n)) as usize], &[(imax(m, n)) as usize]);
    let wnrm = &mut wnrm_s;
    liwork = iwork.len() as i32;
    ldswork = swork.get_shape()[0] as i32;
    notrna = (trana == Trans::NoTranspose);
    notrnb = (tranb == Trans::NoTranspose);
    nb = imax(8, ilaenv(1, "DTRSYL", "", m, n, -(1), -(1)));
    nba = imax(1, (((m + nb) - 1) / nb));
    nbb = imax(1, (((n + nb) - 1) / nb));
    info = 0;
    lquery = ((liwork == -(1)) || (ldswork == -(1)));
    iwork[1_i32] = ((nba + nbb) + 2);
    if lquery {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    }
    if ((!(notrna) && !(trana == Trans::Transpose)) && !(trana == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if ((!(notrnb) && !(tranb == Trans::Transpose)) && !(tranb == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if ((isgn != 1) && (isgn != -(1))) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (lda < imax(1, m)) {
        info = -(7);
    } else if (ldb < imax(1, n)) {
        info = -(9);
    } else if (ldc < imax(1, m)) {
        info = -(11);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((scale, info));
        }
    } else if lquery {
        {
            return Ok((scale, info));
        }
    }
    scale = one;
    if ((m == 0) || (n == 0)) {
        {
            return Ok((scale, info));
        }
    }
    if (((imin(nba, nbb) == 1) || (ldswork < imax(nba, nbb))) || (liwork < iwork[1_i32])) {
        {
            let r_ = dtrsyl(trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, &mut scale)?;
            info = r_;
        }
        {
            return Ok((scale, info));
        }
    }
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    skip = false;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = (((i - 1) * nb) + 1);
            i += st_;
        }
    }
    iwork[(nba + 1)] = (m + 1);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            l1 = iwork[k];
            l2 = (iwork[(k + 1)] - 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (l1, l2, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    'cy3: {
                        if skip {
                            skip = false;
                            break 'cy3;
                        }
                        if (l >= m) {
                            break 'cy3;
                        }
                        if ((a[(l, (l + 1))] != zero) && (a[((l + 1), l)] != zero)) {
                            if ((l + 1) == iwork[(k + 1)]) {
                                iwork[(k + 1)] = (iwork[(k + 1)] + 1);
                                break 'cy3;
                            }
                            skip = true;
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    iwork[(nba + 1)] = (m + 1);
    if (iwork[nba] >= iwork[(nba + 1)]) {
        iwork[nba] = iwork[(nba + 1)];
        nba = (nba - 1);
    }
    pc = (nba + 1);
    skip = false;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[(pc + i)] = (((i - 1) * nb) + 1);
            i += st_;
        }
    }
    iwork[((pc + nbb) + 1)] = (n + 1);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            l1 = iwork[(pc + k)];
            l2 = (iwork[((pc + k) + 1)] - 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (l1, l2, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    'cy6: {
                        if skip {
                            skip = false;
                            break 'cy6;
                        }
                        if (l >= n) {
                            break 'cy6;
                        }
                        if ((b[(l, (l + 1))] != zero) && (b[((l + 1), l)] != zero)) {
                            if ((l + 1) == iwork[((pc + k) + 1)]) {
                                iwork[((pc + k) + 1)] = (iwork[((pc + k) + 1)] + 1);
                                break 'cy6;
                            }
                            skip = true;
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    iwork[((pc + nbb) + 1)] = (n + 1);
    if (iwork[(pc + nbb)] >= iwork[((pc + nbb) + 1)]) {
        iwork[(pc + nbb)] = iwork[((pc + nbb) + 1)];
        nbb = (nbb - 1);
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    swork[(k, l)] = one;
                    k += st_;
                }
            }
            l += st_;
        }
    }
    buf = one;
    awrk = nbb;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = iwork[k];
            k2 = iwork[(k + 1)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nba, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = iwork[l];
                    l2 = iwork[(l + 1)];
                    if notrna {
                        swork[(k, (awrk + l))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (awrk + k))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::One, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    bwrk = (nbb + nba);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = iwork[(pc + k)];
            k2 = iwork[((pc + k) + 1)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = iwork[(pc + l)];
                    l2 = iwork[((pc + l) + 1)];
                    if notrnb {
                        swork[(k, (bwrk + l))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (bwrk + k))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::One, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    sgn = fr(isgn);
    if (notrna && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = dtrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), 1, -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = dtrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = dtrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::Transpose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (notrna && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = iwork[k];
                k2 = iwork[(k + 1)];
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = iwork[(pc + l)];
                        l2 = iwork[((pc + l) + 1)];
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = dtrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = iwork[i];
                                i2 = iwork[(i + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = iwork[(pc + j)];
                                j2 = iwork[((pc + j) + 1)];
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::Transpose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        -(sgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        one,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    }
    scale = swork[(1_i32, 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    scale = fmin(scale, swork[(k, l)]);
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if (scale == zero) {
        iwork[1_i32] = ((nba + nbb) + 2);
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
        {
            return Ok((scale, info));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = iwork[k];
            k2 = iwork[(k + 1)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = iwork[(pc + l)];
                    l2 = iwork[((pc + l) + 1)];
                    scal = (scale / swork[(k, l)]);
                    if (scal != one) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                            ll = lo_;
                            while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                {
                                    let w2_n = (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    dscal((k2 - k1), scal, &mut w2_, 1);
                                    vput_(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                ll += st_;
                            }
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if ((buf != one) && (buf > zero)) {
        scaloc = fmin((scale / smlnum), (one / buf));
        buf = (buf * scaloc);
        scale = (scale / scaloc);
    }
    if ((buf != one) && (buf > zero)) {
        scal = c[(1_i32, 1_i32)];
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        scal = fmax(scal, (c[(k, l)]).abs());
                        l += st_;
                    }
                }
                k += st_;
            }
        }
        scaloc = fmin((bignum / scal), (one / buf));
        buf = (buf * scaloc);
        {
            dlascl(MatrixType::General, -(1), -(1), one, scaloc, m, n, c, ldc)?;
            iwork[1_i32] = 0;
        }
    }
    scale = (scale * buf);
    iwork[1_i32] = ((nba + nbb) + 2);
    swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
    swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    {
        return Ok((scale, info));
    }

    Ok((scale, info))
}

/// Complex Single Precision implementation of `ctrsyl3`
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
pub fn ctrsyl3(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    mut c: &mut Fa<Complex<f32>>,
    ldc: i32,
    mut swork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut ldswork: i32 = 0;
    let mut scale: f32 = zero;
    let mut notrna: bool = false;
    let mut notrnb: bool = false;
    let mut lquery: bool = false;
    let mut awrk: i32 = 0;
    let mut bwrk: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut jj: i32 = 0;
    let mut k: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut l: i32 = 0;
    let mut l1: i32 = 0;
    let mut l2: i32 = 0;
    let mut ll: i32 = 0;
    let mut nba: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbb: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut cnrm: f32 = zero;
    let mut scal: f32 = zero;
    let mut scaloc: f32 = zero;
    let mut scamin: f32 = zero;
    let mut sgn: f32 = zero;
    let mut xnrm: f32 = zero;
    let mut buf: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut csgn: Complex<f32> = czero;
    let mut wnrm_s: Fa<f32> =
        FortranArray::new(&vec![zero; (imax(m, n)) as usize], &[(imax(m, n)) as usize]);
    let wnrm = &mut wnrm_s;
    ldswork = swork.get_shape()[0] as i32;
    notrna = (trana == Trans::NoTranspose);
    notrnb = (tranb == Trans::NoTranspose);
    nb = imax(8, ilaenv(1, "CTRSYL", "", m, n, -(1), -(1)));
    nba = imax(1, (((m + nb) - 1) / nb));
    nbb = imax(1, (((n + nb) - 1) / nb));
    info = 0;
    lquery = (ldswork == -(1));
    if lquery {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    }
    if (!(notrna) && !(trana == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (!(notrnb) && !(tranb == Trans::ConjugateTranspose)) {
        info = -(2);
    } else if ((isgn != 1) && (isgn != -(1))) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (lda < imax(1, m)) {
        info = -(7);
    } else if (ldb < imax(1, n)) {
        info = -(9);
    } else if (ldc < imax(1, m)) {
        info = -(11);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((scale, info));
        }
    } else if lquery {
        {
            return Ok((scale, info));
        }
    }
    scale = one;
    if ((m == 0) || (n == 0)) {
        {
            return Ok((scale, info));
        }
    }
    if ((imin(nba, nbb) == 1) || (ldswork < imax(nba, nbb))) {
        {
            let r_ = ctrsyl(trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, &mut scale)?;
            info = r_;
        }
        {
            return Ok((scale, info));
        }
    }
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    swork[(k, l)] = one;
                    k += st_;
                }
            }
            l += st_;
        }
    }
    buf = one;
    awrk = nbb;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * nb) + 1);
            k2 = (imin((k * nb), m) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nba, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = (((l - 1) * nb) + 1);
                    l2 = (imin((l * nb), m) + 1);
                    if notrna {
                        swork[(k, (awrk + l))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (awrk + k))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::One, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    bwrk = (nbb + nba);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * nb) + 1);
            k2 = (imin((k * nb), n) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = (((l - 1) * nb) + 1);
                    l2 = (imin((l * nb), n) + 1);
                    if notrnb {
                        swork[(k, (bwrk + l))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (bwrk + k))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::One, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    sgn = fr(isgn);
    csgn = T::new(sgn, zero);
    if (notrna && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), 1, -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (notrna && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ctrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = slarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = slarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                csscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    }
    scale = swork[(1_i32, 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    scale = fmin(scale, swork[(k, l)]);
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if (scale == zero) {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
        {
            return Ok((scale, info));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * nb) + 1);
            k2 = (imin((k * nb), m) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = (((l - 1) * nb) + 1);
                    l2 = (imin((l * nb), n) + 1);
                    scal = (scale / swork[(k, l)]);
                    if (scal != one) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                            ll = lo_;
                            while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                {
                                    let w2_n = (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    csscal((k2 - k1), scal, &mut w2_, 1);
                                    vput_(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                ll += st_;
                            }
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if ((buf != one) && (buf > zero)) {
        scaloc = fmin((scale / smlnum), (one / buf));
        buf = (buf * scaloc);
        scale = (scale / scaloc);
    }
    if ((buf != one) && (buf > zero)) {
        scal = fmax(
            ((c[(1_i32, 1_i32)]).real_part()).abs(),
            ((c[(1_i32, 1_i32)]).imag_part()).abs(),
        );
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        scal = fmax(
                            fmax(scal, ((c[(k, l)]).real_part()).abs()),
                            ((c[(k, l)]).imag_part()).abs(),
                        );
                        l += st_;
                    }
                }
                k += st_;
            }
        }
        scaloc = fmin((bignum / scal), (one / buf));
        buf = (buf * scaloc);
        {
            clascl(MatrixType::General, -(1), -(1), one, scaloc, m, n, c, ldc)?;
            iinfo = 0;
        }
    }
    scale = (scale * buf);
    swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
    swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    {
        return Ok((scale, info));
    }

    Ok((scale, info))
}

/// Complex Double Precision implementation of `ztrsyl3`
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
pub fn ztrsyl3(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    m: i32,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut c: &mut Fa<Complex<f64>>,
    ldc: i32,
    mut swork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut ldswork: i32 = 0;
    let mut scale: f64 = zero;
    let mut notrna: bool = false;
    let mut notrnb: bool = false;
    let mut lquery: bool = false;
    let mut awrk: i32 = 0;
    let mut bwrk: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut jj: i32 = 0;
    let mut k: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut l: i32 = 0;
    let mut l1: i32 = 0;
    let mut l2: i32 = 0;
    let mut ll: i32 = 0;
    let mut nba: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbb: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut cnrm: f64 = zero;
    let mut scal: f64 = zero;
    let mut scaloc: f64 = zero;
    let mut scamin: f64 = zero;
    let mut sgn: f64 = zero;
    let mut xnrm: f64 = zero;
    let mut buf: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut csgn: Complex<f64> = czero;
    let mut wnrm_s: Fa<f64> =
        FortranArray::new(&vec![zero; (imax(m, n)) as usize], &[(imax(m, n)) as usize]);
    let wnrm = &mut wnrm_s;
    ldswork = swork.get_shape()[0] as i32;
    notrna = (trana == Trans::NoTranspose);
    notrnb = (tranb == Trans::NoTranspose);
    nb = imax(8, ilaenv(1, "ZTRSYL", "", m, n, -(1), -(1)));
    nba = imax(1, (((m + nb) - 1) / nb));
    nbb = imax(1, (((n + nb) - 1) / nb));
    info = 0;
    lquery = (ldswork == -(1));
    if lquery {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    }
    if (!(notrna) && !(trana == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (!(notrnb) && !(tranb == Trans::ConjugateTranspose)) {
        info = -(2);
    } else if ((isgn != 1) && (isgn != -(1))) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (lda < imax(1, m)) {
        info = -(7);
    } else if (ldb < imax(1, n)) {
        info = -(9);
    } else if (ldc < imax(1, m)) {
        info = -(11);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((scale, info));
        }
    } else if lquery {
        {
            return Ok((scale, info));
        }
    }
    scale = one;
    if ((m == 0) || (n == 0)) {
        {
            return Ok((scale, info));
        }
    }
    if ((imin(nba, nbb) == 1) || (ldswork < imax(nba, nbb))) {
        {
            let r_ = ztrsyl(trana, tranb, isgn, m, n, a, lda, b, ldb, c, ldc, &mut scale)?;
            info = r_;
        }
        {
            return Ok((scale, info));
        }
    }
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                k = lo_;
                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                    swork[(k, l)] = one;
                    k += st_;
                }
            }
            l += st_;
        }
    }
    buf = one;
    awrk = nbb;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * nb) + 1);
            k2 = (imin((k * nb), m) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nba, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = (((l - 1) * nb) + 1);
                    l2 = (imin((l * nb), m) + 1);
                    if notrna {
                        swork[(k, (awrk + l))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (awrk + k))] = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::One, (k2 - k1), (l2 - l1), &w2_, lda, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    bwrk = (nbb + nba);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * nb) + 1);
            k2 = (imin((k * nb), n) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (k, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = (((l - 1) * nb) + 1);
                    l2 = (imin((l * nb), n) + 1);
                    if notrnb {
                        swork[(k, (bwrk + l))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    } else {
                        swork[(l, (bwrk + k))] = {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::One, (k2 - k1), (l2 - l1), &w2_, ldb, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    sgn = fr(isgn);
    csgn = T::new(sgn, zero);
    if (notrna && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ztrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), 1, -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && notrnb) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ztrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((l + 1), nbb, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (l1 - 1 + (j1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (!(notrna) && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ztrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((k + 1), nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (k1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    } else if (notrna && !(notrnb)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (nba, 1, -(1));
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                k1 = (((k - 1) * nb) + 1);
                k2 = (imin((k * nb), m) + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (nbb, 1, -(1));
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        l1 = (((l - 1) * nb) + 1);
                        l2 = (imin((l * nb), n) + 1);
                        {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (k1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (k2 - k1)),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (l1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (ldc).max(1),
                                (((c.len() as i32
                                    - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldc).max(1)
                                    - 1)
                                    / (ldc).max(1))
                                .max(1),
                            );
                            let mut w6_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                            );
                            let w6_o = w6_.clone();
                            let r_ = ztrsyl(
                                trana,
                                tranb,
                                isgn,
                                (k2 - k1),
                                (l2 - l1),
                                &w2_,
                                lda,
                                &w4_,
                                ldb,
                                &mut w6_,
                                ldc,
                                &mut scaloc,
                            )?;
                            iinfo = r_;
                            mput_(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (l2 - l1))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        info = imax(info, iinfo);
                        if ((scaloc * swork[(k, l)]) == zero) {
                            if (scaloc == zero) {
                                buf = zero;
                            } else {
                                buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                jj = lo_;
                                while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            swork[(ll, jj)] = fmin(
                                                bignum,
                                                (swork[(ll, jj)]
                                                    / (lit(2.0)).powi(fexponent(scaloc))),
                                            );
                                            ll += st_;
                                        }
                                    }
                                    jj += st_;
                                }
                            }
                        }
                        swork[(k, l)] = (scaloc * swork[(k, l)]);
                        xnrm = {
                            let w2_ld = (ldc).max(1);
                            let w2_ = mwin(
                                c,
                                (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((c.len() as i32
                                        - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (l2 - l1)),
                                ),
                            );
                            let w4_n = (wnrm.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (k2 - k1), (l2 - l1), &w2_, ldc, &mut w4_);
                            vput_(
                                wnrm,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (l2 - l1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), m) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (l2 - l1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (i2 - i1),
                                        (l2 - l1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (l2 - l1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(i, l)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(i, l)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                anrm = swork[(i, (awrk + k))];
                                scaloc = {
                                    let r_ = dlarmm(anrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(i, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        ll = lo_;
                                        while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((i2 - i1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (i1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            ll += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(i, l)] = (scamin * scaloc);
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (k1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (k2 - k1))),
                                        ),
                                    );
                                    let w4_ld = (ldc).max(1);
                                    let w4_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((l2 - l1), (k2 - k1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (l2 - l1),
                                        (k2 - k1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldc,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (i1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (l2 - l1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                i += st_;
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                j1 = (((j - 1) * nb) + 1);
                                j2 = (imin((j * nb), n) + 1);
                                cnrm = {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (wnrm.len() as i32 - 0).max(1);
                                    let mut w4_ = vwin(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlange(
                                        Norm::Inf,
                                        (k2 - k1),
                                        (j2 - j1),
                                        &w2_,
                                        ldc,
                                        &mut w4_,
                                    );
                                    vput_(
                                        wnrm,
                                        0,
                                        i32::min(w4_n, i32::max(1, i32::max((k2 - k1), (j2 - j1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                    r_
                                };
                                scamin = fmin(swork[(k, j)], swork[(k, l)]);
                                cnrm = (cnrm * (scamin / swork[(k, j)]));
                                xnrm = (xnrm * (scamin / swork[(k, l)]));
                                bnrm = swork[(l, (bwrk + j))];
                                scaloc = {
                                    let r_ = dlarmm(bnrm, xnrm, cnrm);
                                    r_
                                };
                                if ((scaloc * scamin) == zero) {
                                    buf = (buf * (lit(2.0)).powi(fexponent(scaloc)));
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                                ll = lo_;
                                                while (st_ > 0 && ll <= hi_)
                                                    || (st_ < 0 && ll >= hi_)
                                                {
                                                    swork[(ll, jj)] = fmin(
                                                        bignum,
                                                        (swork[(ll, jj)]
                                                            / (lit(2.0)).powi(fexponent(scaloc))),
                                                    );
                                                    ll += st_;
                                                }
                                            }
                                            jj += st_;
                                        }
                                    }
                                    scamin = (scamin / (lit(2.0)).powi(fexponent(scaloc)));
                                    scaloc = (scaloc / (lit(2.0)).powi(fexponent(scaloc)));
                                }
                                cnrm = (cnrm * scaloc);
                                xnrm = (xnrm * scaloc);
                                scal = ((scamin / swork[(k, l)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                scal = ((scamin / swork[(k, j)]) * scaloc);
                                if (scal != one) {
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (j1, (j2 - 1), 1);
                                        jj = lo_;
                                        while (st_ > 0 && jj <= hi_) || (st_ < 0 && jj >= hi_) {
                                            {
                                                let w2_n =
                                                    (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                zdscal((k2 - k1), scal, &mut w2_, 1);
                                                vput_(
                                                    c,
                                                    (k1 - 1 + (jj - 1) * (c.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + ((k2 - k1) - 1) * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            jj += st_;
                                        }
                                    }
                                }
                                swork[(k, l)] = (scamin * scaloc);
                                swork[(k, j)] = (scamin * scaloc);
                                {
                                    let w2_ld = (ldc).max(1);
                                    let w2_ = mwin(
                                        c,
                                        (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((c.len() as i32
                                                - (k1 - 1 + (l1 - 1) * (c.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((k2 - k1), (l2 - l1))),
                                        ),
                                    );
                                    let w4_ld = (ldb).max(1);
                                    let w4_ = mwin(
                                        b,
                                        (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((b.len() as i32
                                                - (j1 - 1 + (l1 - 1) * (b.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((j2 - j1), (l2 - l1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldc).max(1),
                                        (((c.len() as i32
                                            - (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldc).max(1)
                                            - 1)
                                            / (ldc).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::ConjugateTranspose,
                                        (k2 - k1),
                                        (j2 - j1),
                                        (l2 - l1),
                                        neg(csgn),
                                        &w2_,
                                        ldc,
                                        &w4_,
                                        ldb,
                                        cone,
                                        &mut w6_,
                                        ldc,
                                    )?;
                                    mput_(
                                        c,
                                        (k1 - 1 + (j1 - 1) * (c.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (j2 - j1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                j += st_;
                            }
                        }
                        l += st_;
                    }
                }
                k += st_;
            }
        }
    }
    scale = swork[(1_i32, 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    scale = fmin(scale, swork[(k, l)]);
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if (scale == zero) {
        swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
        swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
        {
            return Ok((scale, info));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * nb) + 1);
            k2 = (imin((k * nb), m) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nbb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    l1 = (((l - 1) * nb) + 1);
                    l2 = (imin((l * nb), n) + 1);
                    scal = (scale / swork[(k, l)]);
                    if (scal != one) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (l1, (l2 - 1), 1);
                            ll = lo_;
                            while (st_ > 0 && ll <= hi_) || (st_ < 0 && ll >= hi_) {
                                {
                                    let w2_n = (1 + (((k2 - k1) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    zdscal((k2 - k1), scal, &mut w2_, 1);
                                    vput_(
                                        c,
                                        (k1 - 1 + (ll - 1) * (c.get_shape()[0] as i32)),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + ((k2 - k1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                ll += st_;
                            }
                        }
                    }
                    l += st_;
                }
            }
            k += st_;
        }
    }
    if ((buf != one) && (buf > zero)) {
        scaloc = fmin((scale / smlnum), (one / buf));
        buf = (buf * scaloc);
        scale = (scale / scaloc);
    }
    if ((buf != one) && (buf > zero)) {
        scal = fmax(
            ((c[(1_i32, 1_i32)]).real_part()).abs(),
            ((c[(1_i32, 1_i32)]).imag_part()).abs(),
        );
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        scal = fmax(
                            fmax(scal, ((c[(k, l)]).real_part()).abs()),
                            ((c[(k, l)]).imag_part()).abs(),
                        );
                        l += st_;
                    }
                }
                k += st_;
            }
        }
        scaloc = fmin((bignum / scal), (one / buf));
        buf = (buf * scaloc);
        {
            zlascl(MatrixType::General, -(1), -(1), one, scaloc, m, n, c, ldc)?;
            iinfo = 0;
        }
    }
    scale = (scale * buf);
    swork[(1_i32, 1_i32)] = fr(imax(nba, nbb));
    swork[(2_i32, 1_i32)] = fr(((2 * nbb) + nba));
    {
        return Ok((scale, info));
    }

    Ok((scale, info))
}

/// Real Single Precision implementation of `slatrs3`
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
pub fn slatrs3(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut scale: &mut Fa<f32>,
    mut cnorm: &mut Fa<f32>,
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
    let mut lquery: bool = false;
    let mut notran: bool = false;
    let mut nounit: bool = false;
    let mut upper: bool = false;
    let mut awrk: i32 = 0;
    let mut i: i32 = 0;
    let mut ifirst: i32 = 0;
    let mut iinc: i32 = 0;
    let mut ilast: i32 = 0;
    let mut ii: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut j: i32 = 0;
    let mut jfirst: i32 = 0;
    let mut jinc: i32 = 0;
    let mut jlast: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut k: i32 = 0;
    let mut kk: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut lanrm: i32 = 0;
    let mut lds: i32 = 0;
    let mut lscale: i32 = 0;
    let mut nb: i32 = 0;
    let mut nba: i32 = 0;
    let mut nbx: i32 = 0;
    let mut rhs: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut rscal: f32 = zero;
    let mut scal: f32 = zero;
    let mut scaloc: f32 = zero;
    let mut scamin: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut tmax: f32 = zero;
    let mut w_s: Fa<f32> = FortranArray::new(&vec![zero; (64) as usize], &[(64) as usize]);
    let w = &mut w_s;
    let mut xnrm_s: Fa<f32> = FortranArray::new(&vec![zero; (32) as usize], &[(32) as usize]);
    let xnrm = &mut xnrm_s;
    lwork = work.len() as i32;
    info = 0;
    upper = (uplo == Uplo::Upper);
    notran = (trans == Trans::NoTranspose);
    nounit = (diag == Diag::NonUnit);
    lquery = (lwork == -(1));
    nb = imax(8, ilaenv(1, "SLATRS", "", n, n, -(1), -(1)));
    nb = imin(64, nb);
    nba = imax(1, (((n + nb) - 1) / nb));
    nbx = imax(1, (((nrhs + 32) - 1) / 32));
    lscale = (nba * imax(nba, imin(nrhs, 32)));
    lds = nba;
    lanrm = (nba * nba);
    awrk = lscale;
    if (imin(n, nrhs) == 0) {
        lwmin = 1;
    } else {
        lwmin = (lscale + lanrm);
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (!(nounit) && !(diag == Diag::Unit)) {
        info = -(3);
    } else if (!(normin) && !(!normin)) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (lda < imax(1, n)) {
        info = -(8);
    } else if (ldx < imax(1, n)) {
        info = -(10);
    } else if (!(lquery) && (lwork < lwmin)) {
        info = -(14);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        kk = lo_;
        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
            scale[kk] = one;
            kk += st_;
        }
    }
    if (imin(n, nrhs) == 0) {
        {
            return Ok(());
        }
    }
    bignum = slamch(MachineParam::OverflowThreshold);
    smlnum = slamch(MachineParam::SafeMin);
    if (nrhs < 2) {
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            let r_ = slatrs(uplo, trans, diag, normin, n, a, lda, &mut w2_, cnorm)?;
            scale[1_i32] = r_;
            info = 0;
            vput_(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = slatrs(uplo, trans, diag, true, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    tmax = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            j1 = (((j - 1) * nb) + 1);
            j2 = (imin((j * nb), n) + 1);
            if upper {
                ifirst = 1;
                ilast = (j - 1);
            } else {
                ifirst = (j + 1);
                ilast = nba;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (((i - 1) * nb) + 1);
                    i2 = (imin((i * nb), n) + 1);
                    if notran {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::Inf, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + i) + ((j - 1) * nba))] = anrm;
                    } else {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = slange(Norm::One, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + j) + ((i - 1) * nba))] = anrm;
                    }
                    tmax = fmax(tmax, anrm);
                    i += st_;
                }
            }
            j += st_;
        }
    }
    if !(tmax <= slamch(MachineParam::OverflowThreshold)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = slatrs(uplo, trans, diag, false, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbx, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * 32) + 1);
            k2 = (imin((k * 32), nrhs) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[(i + (kk * lds))] = one;
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            if notran {
                if upper {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                } else {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                }
            } else {
                if upper {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                } else {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (jfirst, jlast, jinc);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    j1 = (((j - 1) * nb) + 1);
                    j2 = (imin((j * nb), n) + 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                        kk = lo_;
                        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                            rhs = ((k1 + kk) - 1);
                            if (kk == 1) {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        false,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = slatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        true,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            xnrm[kk] = {
                                let w2_ld = (ldx).max(1);
                                let w2_ = mwin(
                                    x,
                                    (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(
                                        ((x.len() as i32
                                            - (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (1)),
                                    ),
                                );
                                let w4_n = (w.len() as i32 - 0).max(1);
                                let mut w4_ = vwin(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                );
                                let w4_o = w4_.clone();
                                let r_ = slange(Norm::Inf, (j2 - j1), 1, &w2_, ldx, &mut w4_);
                                vput_(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                    &w4_,
                                    &w4_o,
                                );
                                r_
                            };
                            if (scaloc == zero) {
                                scale[rhs] = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j1 - 1), 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = zero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (j2, n, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = zero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        work[(ii + (kk * lds))] = one;
                                        ii += st_;
                                    }
                                }
                                scaloc = one;
                            } else if ((scaloc * work[(j + (kk * lds))]) == zero) {
                                scal = (work[(j + (kk * lds))] / smlnum);
                                scaloc = (scaloc * scal);
                                work[(j + (kk * lds))] = smlnum;
                                rscal = (one / scaloc);
                                if ((xnrm[kk] * rscal) <= bignum) {
                                    xnrm[kk] = (xnrm[kk] * rscal);
                                    {
                                        let w2_n = (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        sscal((j2 - j1), rscal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                    scaloc = one;
                                } else {
                                    scale[rhs] = zero;
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            x[(ii, kk)] = zero;
                                            ii += st_;
                                        }
                                    }
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            work[(ii + (kk * lds))] = one;
                                            ii += st_;
                                        }
                                    }
                                    scaloc = one;
                                }
                            }
                            scaloc = (scaloc * work[(j + (kk * lds))]);
                            work[(j + (kk * lds))] = scaloc;
                            kk += st_;
                        }
                    }
                    if notran {
                        if upper {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        } else {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        }
                    } else {
                        if upper {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        } else {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, iinc);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            i1 = (((i - 1) * nb) + 1);
                            i2 = (imin((i * nb), n) + 1);
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                                kk = lo_;
                                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                                    rhs = ((k1 + kk) - 1);
                                    scamin = fmin(work[(i + (kk * lds))], work[(j + (kk * lds))]);
                                    bnrm = {
                                        let w2_ld = (ldx).max(1);
                                        let w2_ = mwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(
                                                ((x.len() as i32
                                                    - (i1 - 1
                                                        + (rhs - 1) * (x.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, (1)),
                                            ),
                                        );
                                        let w4_n = (w.len() as i32 - 0).max(1);
                                        let mut w4_ = vwin(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                        );
                                        let w4_o = w4_.clone();
                                        let r_ =
                                            slange(Norm::Inf, (i2 - i1), 1, &w2_, ldx, &mut w4_);
                                        vput_(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                            &w4_,
                                            &w4_o,
                                        );
                                        r_
                                    };
                                    bnrm = (bnrm * (scamin / work[(i + (kk * lds))]));
                                    xnrm[kk] = (xnrm[kk] * (scamin / work[(j + (kk * lds))]));
                                    anrm = work[((awrk + i) + ((j - 1) * nba))];
                                    scaloc = {
                                        let r_ = slarmm(anrm, xnrm[kk], bnrm);
                                        r_
                                    };
                                    scal = ((scamin / work[(i + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            sscal((i2 - i1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(i + (kk * lds))] = (scamin * scaloc);
                                    }
                                    scal = ((scamin / work[(j + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            sscal((j2 - j1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(j + (kk * lds))] = (scamin * scaloc);
                                    }
                                    kk += st_;
                                }
                            }
                            if notran {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        one,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        one,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            }
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            scale[rhs] = fmin(scale[rhs], work[(i + (kk * lds))]);
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    if ((scale[rhs] != one) && (scale[rhs] != zero)) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), n) + 1);
                                scal = (scale[rhs] / work[(i + (kk * lds))]);
                                if (scal != one) {
                                    {
                                        let w2_n = (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        sscal((i2 - i1), scal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                i += st_;
                            }
                        }
                    }
                    kk += st_;
                }
            }
            k += st_;
        }
    }
    {
        return Ok(());
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };

    Ok(())
}

/// Real Double Precision implementation of `dlatrs3`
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
pub fn dlatrs3(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut scale: &mut Fa<f64>,
    mut cnorm: &mut Fa<f64>,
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
    let mut lquery: bool = false;
    let mut notran: bool = false;
    let mut nounit: bool = false;
    let mut upper: bool = false;
    let mut awrk: i32 = 0;
    let mut i: i32 = 0;
    let mut ifirst: i32 = 0;
    let mut iinc: i32 = 0;
    let mut ilast: i32 = 0;
    let mut ii: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut j: i32 = 0;
    let mut jfirst: i32 = 0;
    let mut jinc: i32 = 0;
    let mut jlast: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut k: i32 = 0;
    let mut kk: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut lanrm: i32 = 0;
    let mut lds: i32 = 0;
    let mut lscale: i32 = 0;
    let mut nb: i32 = 0;
    let mut nba: i32 = 0;
    let mut nbx: i32 = 0;
    let mut rhs: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut rscal: f64 = zero;
    let mut scal: f64 = zero;
    let mut scaloc: f64 = zero;
    let mut scamin: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut tmax: f64 = zero;
    let mut w_s: Fa<f64> = FortranArray::new(&vec![zero; (64) as usize], &[(64) as usize]);
    let w = &mut w_s;
    let mut xnrm_s: Fa<f64> = FortranArray::new(&vec![zero; (32) as usize], &[(32) as usize]);
    let xnrm = &mut xnrm_s;
    lwork = work.len() as i32;
    info = 0;
    upper = (uplo == Uplo::Upper);
    notran = (trans == Trans::NoTranspose);
    nounit = (diag == Diag::NonUnit);
    lquery = (lwork == -(1));
    nb = imax(8, ilaenv(1, "DLATRS", "", n, n, -(1), -(1)));
    nb = imin(64, nb);
    nba = imax(1, (((n + nb) - 1) / nb));
    nbx = imax(1, (((nrhs + 32) - 1) / 32));
    lscale = (nba * imax(nba, imin(nrhs, 32)));
    lds = nba;
    lanrm = (nba * nba);
    awrk = lscale;
    if (imin(n, nrhs) == 0) {
        lwmin = 1;
    } else {
        lwmin = (lscale + lanrm);
    }
    work[1_i32] = fr(lwmin);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (!(nounit) && !(diag == Diag::Unit)) {
        info = -(3);
    } else if (!(normin) && !(!normin)) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (lda < imax(1, n)) {
        info = -(8);
    } else if (ldx < imax(1, n)) {
        info = -(10);
    } else if (!(lquery) && (lwork < lwmin)) {
        info = -(14);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        kk = lo_;
        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
            scale[kk] = one;
            kk += st_;
        }
    }
    if (imin(n, nrhs) == 0) {
        {
            return Ok(());
        }
    }
    bignum = dlamch(MachineParam::OverflowThreshold);
    smlnum = dlamch(MachineParam::SafeMin);
    if (nrhs < 2) {
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            let r_ = dlatrs(uplo, trans, diag, normin, n, a, lda, &mut w2_, cnorm)?;
            scale[1_i32] = r_;
            info = 0;
            vput_(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = dlatrs(uplo, trans, diag, true, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    tmax = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            j1 = (((j - 1) * nb) + 1);
            j2 = (imin((j * nb), n) + 1);
            if upper {
                ifirst = 1;
                ilast = (j - 1);
            } else {
                ifirst = (j + 1);
                ilast = nba;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (((i - 1) * nb) + 1);
                    i2 = (imin((i * nb), n) + 1);
                    if notran {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::Inf, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + i) + ((j - 1) * nba))] = anrm;
                    } else {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = dlange(Norm::One, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + j) + ((i - 1) * nba))] = anrm;
                    }
                    tmax = fmax(tmax, anrm);
                    i += st_;
                }
            }
            j += st_;
        }
    }
    if !(tmax <= dlamch(MachineParam::OverflowThreshold)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = dlatrs(uplo, trans, diag, false, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbx, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * 32) + 1);
            k2 = (imin((k * 32), nrhs) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[(i + (kk * lds))] = one;
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            if notran {
                if upper {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                } else {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                }
            } else {
                if upper {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                } else {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (jfirst, jlast, jinc);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    j1 = (((j - 1) * nb) + 1);
                    j2 = (imin((j * nb), n) + 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                        kk = lo_;
                        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                            rhs = ((k1 + kk) - 1);
                            if (kk == 1) {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        false,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = dlatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        true,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            xnrm[kk] = {
                                let w2_ld = (ldx).max(1);
                                let w2_ = mwin(
                                    x,
                                    (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(
                                        ((x.len() as i32
                                            - (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (1)),
                                    ),
                                );
                                let w4_n = (w.len() as i32 - 0).max(1);
                                let mut w4_ = vwin(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                );
                                let w4_o = w4_.clone();
                                let r_ = dlange(Norm::Inf, (j2 - j1), 1, &w2_, ldx, &mut w4_);
                                vput_(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                    &w4_,
                                    &w4_o,
                                );
                                r_
                            };
                            if (scaloc == zero) {
                                scale[rhs] = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j1 - 1), 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = zero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (j2, n, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = zero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        work[(ii + (kk * lds))] = one;
                                        ii += st_;
                                    }
                                }
                                scaloc = one;
                            } else if ((scaloc * work[(j + (kk * lds))]) == zero) {
                                scal = (work[(j + (kk * lds))] / smlnum);
                                scaloc = (scaloc * scal);
                                work[(j + (kk * lds))] = smlnum;
                                rscal = (one / scaloc);
                                if ((xnrm[kk] * rscal) <= bignum) {
                                    xnrm[kk] = (xnrm[kk] * rscal);
                                    {
                                        let w2_n = (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        dscal((j2 - j1), rscal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                    scaloc = one;
                                } else {
                                    scale[rhs] = zero;
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            x[(ii, kk)] = zero;
                                            ii += st_;
                                        }
                                    }
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            work[(ii + (kk * lds))] = one;
                                            ii += st_;
                                        }
                                    }
                                    scaloc = one;
                                }
                            }
                            scaloc = (scaloc * work[(j + (kk * lds))]);
                            work[(j + (kk * lds))] = scaloc;
                            kk += st_;
                        }
                    }
                    if notran {
                        if upper {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        } else {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        }
                    } else {
                        if upper {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        } else {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, iinc);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            i1 = (((i - 1) * nb) + 1);
                            i2 = (imin((i * nb), n) + 1);
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                                kk = lo_;
                                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                                    rhs = ((k1 + kk) - 1);
                                    scamin = fmin(work[(i + (kk * lds))], work[(j + (kk * lds))]);
                                    bnrm = {
                                        let w2_ld = (ldx).max(1);
                                        let w2_ = mwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(
                                                ((x.len() as i32
                                                    - (i1 - 1
                                                        + (rhs - 1) * (x.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, (1)),
                                            ),
                                        );
                                        let w4_n = (w.len() as i32 - 0).max(1);
                                        let mut w4_ = vwin(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                        );
                                        let w4_o = w4_.clone();
                                        let r_ =
                                            dlange(Norm::Inf, (i2 - i1), 1, &w2_, ldx, &mut w4_);
                                        vput_(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                            &w4_,
                                            &w4_o,
                                        );
                                        r_
                                    };
                                    bnrm = (bnrm * (scamin / work[(i + (kk * lds))]));
                                    xnrm[kk] = (xnrm[kk] * (scamin / work[(j + (kk * lds))]));
                                    anrm = work[((awrk + i) + ((j - 1) * nba))];
                                    scaloc = {
                                        let r_ = dlarmm(anrm, xnrm[kk], bnrm);
                                        r_
                                    };
                                    scal = ((scamin / work[(i + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            dscal((i2 - i1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(i + (kk * lds))] = (scamin * scaloc);
                                    }
                                    scal = ((scamin / work[(j + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            dscal((j2 - j1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(j + (kk * lds))] = (scamin * scaloc);
                                    }
                                    kk += st_;
                                }
                            }
                            if notran {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        one,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        -(one),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        one,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            }
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            scale[rhs] = fmin(scale[rhs], work[(i + (kk * lds))]);
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    if ((scale[rhs] != one) && (scale[rhs] != zero)) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), n) + 1);
                                scal = (scale[rhs] / work[(i + (kk * lds))]);
                                if (scal != one) {
                                    {
                                        let w2_n = (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        dscal((i2 - i1), scal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                i += st_;
                            }
                        }
                    }
                    kk += st_;
                }
            }
            k += st_;
        }
    }
    work[1_i32] = fr(lwmin);
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `clatrs3`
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
pub fn clatrs3(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut scale: &mut Fa<f32>,
    mut cnorm: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut notran: bool = false;
    let mut nounit: bool = false;
    let mut upper: bool = false;
    let mut awrk: i32 = 0;
    let mut i: i32 = 0;
    let mut ifirst: i32 = 0;
    let mut iinc: i32 = 0;
    let mut ilast: i32 = 0;
    let mut ii: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut j: i32 = 0;
    let mut jfirst: i32 = 0;
    let mut jinc: i32 = 0;
    let mut jlast: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut k: i32 = 0;
    let mut kk: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut lanrm: i32 = 0;
    let mut lds: i32 = 0;
    let mut lscale: i32 = 0;
    let mut nb: i32 = 0;
    let mut nba: i32 = 0;
    let mut nbx: i32 = 0;
    let mut rhs: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut rscal: f32 = zero;
    let mut scal: f32 = zero;
    let mut scaloc: f32 = zero;
    let mut scamin: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut tmax: f32 = zero;
    let mut w_s: Fa<f32> = FortranArray::new(&vec![zero; (64) as usize], &[(64) as usize]);
    let w = &mut w_s;
    let mut xnrm_s: Fa<f32> = FortranArray::new(&vec![zero; (32) as usize], &[(32) as usize]);
    let xnrm = &mut xnrm_s;
    lwork = work.len() as i32;
    info = 0;
    upper = (uplo == Uplo::Upper);
    notran = (trans == Trans::NoTranspose);
    nounit = (diag == Diag::NonUnit);
    lquery = (lwork == -(1));
    nb = imax(8, ilaenv(1, "CLATRS", "", n, n, -(1), -(1)));
    nb = imin(64, nb);
    nba = imax(1, (((n + nb) - 1) / nb));
    nbx = imax(1, (((nrhs + 32) - 1) / 32));
    lscale = (nba * imax(nba, imin(nrhs, 32)));
    lds = nba;
    lanrm = (nba * nba);
    awrk = lscale;
    if (imin(n, nrhs) == 0) {
        lwmin = 1;
    } else {
        lwmin = (lscale + lanrm);
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (!(nounit) && !(diag == Diag::Unit)) {
        info = -(3);
    } else if (!(normin) && !(!normin)) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (lda < imax(1, n)) {
        info = -(8);
    } else if (ldx < imax(1, n)) {
        info = -(10);
    } else if (!(lquery) && (lwork < lwmin)) {
        info = -(14);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        kk = lo_;
        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
            scale[kk] = one;
            kk += st_;
        }
    }
    if (imin(n, nrhs) == 0) {
        {
            return Ok(());
        }
    }
    bignum = slamch(MachineParam::OverflowThreshold);
    smlnum = slamch(MachineParam::SafeMin);
    if (nrhs < 2) {
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            let r_ = clatrs(uplo, trans, diag, normin, n, a, lda, &mut w2_, cnorm)?;
            scale[1_i32] = r_;
            info = 0;
            vput_(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = clatrs(uplo, trans, diag, true, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    tmax = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            j1 = (((j - 1) * nb) + 1);
            j2 = (imin((j * nb), n) + 1);
            if upper {
                ifirst = 1;
                ilast = (j - 1);
            } else {
                ifirst = (j + 1);
                ilast = nba;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (((i - 1) * nb) + 1);
                    i2 = (imin((i * nb), n) + 1);
                    if notran {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::Inf, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + i) + ((j - 1) * nba))] = anrm;
                    } else {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = clange(Norm::One, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + j) + ((i - 1) * nba))] = anrm;
                    }
                    tmax = fmax(tmax, anrm);
                    i += st_;
                }
            }
            j += st_;
        }
    }
    if !(tmax <= slamch(MachineParam::OverflowThreshold)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = clatrs(uplo, trans, diag, false, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbx, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * 32) + 1);
            k2 = (imin((k * 32), nrhs) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[(i + (kk * lds))] = one;
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            if notran {
                if upper {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                } else {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                }
            } else {
                if upper {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                } else {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (jfirst, jlast, jinc);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    j1 = (((j - 1) * nb) + 1);
                    j2 = (imin((j * nb), n) + 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                        kk = lo_;
                        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                            rhs = ((k1 + kk) - 1);
                            if (kk == 1) {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        false,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = clatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        true,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            xnrm[kk] = {
                                let w2_ld = (ldx).max(1);
                                let w2_ = mwin(
                                    x,
                                    (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(
                                        ((x.len() as i32
                                            - (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (1)),
                                    ),
                                );
                                let w4_n = (w.len() as i32 - 0).max(1);
                                let mut w4_ = vwin(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                );
                                let w4_o = w4_.clone();
                                let r_ = clange(Norm::Inf, (j2 - j1), 1, &w2_, ldx, &mut w4_);
                                vput_(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                    &w4_,
                                    &w4_o,
                                );
                                r_
                            };
                            if (scaloc == zero) {
                                scale[rhs] = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j1 - 1), 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = czero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (j2, n, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = czero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        work[(ii + (kk * lds))] = one;
                                        ii += st_;
                                    }
                                }
                                scaloc = one;
                            } else if ((scaloc * work[(j + (kk * lds))]) == zero) {
                                scal = (work[(j + (kk * lds))] / smlnum);
                                scaloc = (scaloc * scal);
                                work[(j + (kk * lds))] = smlnum;
                                rscal = (one / scaloc);
                                if ((xnrm[kk] * rscal) <= bignum) {
                                    xnrm[kk] = (xnrm[kk] * rscal);
                                    {
                                        let w2_n = (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        csscal((j2 - j1), rscal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                    scaloc = one;
                                } else {
                                    scale[rhs] = zero;
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            x[(ii, kk)] = czero;
                                            ii += st_;
                                        }
                                    }
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            work[(ii + (kk * lds))] = one;
                                            ii += st_;
                                        }
                                    }
                                    scaloc = one;
                                }
                            }
                            scaloc = (scaloc * work[(j + (kk * lds))]);
                            work[(j + (kk * lds))] = scaloc;
                            kk += st_;
                        }
                    }
                    if notran {
                        if upper {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        } else {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        }
                    } else {
                        if upper {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        } else {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, iinc);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            i1 = (((i - 1) * nb) + 1);
                            i2 = (imin((i * nb), n) + 1);
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                                kk = lo_;
                                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                                    rhs = ((k1 + kk) - 1);
                                    scamin = fmin(work[(i + (kk * lds))], work[(j + (kk * lds))]);
                                    bnrm = {
                                        let w2_ld = (ldx).max(1);
                                        let w2_ = mwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(
                                                ((x.len() as i32
                                                    - (i1 - 1
                                                        + (rhs - 1) * (x.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, (1)),
                                            ),
                                        );
                                        let w4_n = (w.len() as i32 - 0).max(1);
                                        let mut w4_ = vwin(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                        );
                                        let w4_o = w4_.clone();
                                        let r_ =
                                            clange(Norm::Inf, (i2 - i1), 1, &w2_, ldx, &mut w4_);
                                        vput_(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                            &w4_,
                                            &w4_o,
                                        );
                                        r_
                                    };
                                    bnrm = (bnrm * (scamin / work[(i + (kk * lds))]));
                                    xnrm[kk] = (xnrm[kk] * (scamin / work[(j + (kk * lds))]));
                                    anrm = work[((awrk + i) + ((j - 1) * nba))];
                                    scaloc = {
                                        let r_ = slarmm(anrm, xnrm[kk], bnrm);
                                        r_
                                    };
                                    scal = ((scamin / work[(i + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            csscal((i2 - i1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(i + (kk * lds))] = (scamin * scaloc);
                                    }
                                    scal = ((scamin / work[(j + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            csscal((j2 - j1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(j + (kk * lds))] = (scamin * scaloc);
                                    }
                                    kk += st_;
                                }
                            }
                            if notran {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else if (trans == Trans::Transpose) {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    cgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            }
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            scale[rhs] = fmin(scale[rhs], work[(i + (kk * lds))]);
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    if ((scale[rhs] != one) && (scale[rhs] != zero)) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), n) + 1);
                                scal = (scale[rhs] / work[(i + (kk * lds))]);
                                if (scal != one) {
                                    {
                                        let w2_n = (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        csscal((i2 - i1), scal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                i += st_;
                            }
                        }
                    }
                    kk += st_;
                }
            }
            k += st_;
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlatrs3`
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
pub fn zlatrs3(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    normin: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut scale: &mut Fa<f64>,
    mut cnorm: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut notran: bool = false;
    let mut nounit: bool = false;
    let mut upper: bool = false;
    let mut awrk: i32 = 0;
    let mut i: i32 = 0;
    let mut ifirst: i32 = 0;
    let mut iinc: i32 = 0;
    let mut ilast: i32 = 0;
    let mut ii: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut j: i32 = 0;
    let mut jfirst: i32 = 0;
    let mut jinc: i32 = 0;
    let mut jlast: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut k: i32 = 0;
    let mut kk: i32 = 0;
    let mut k1: i32 = 0;
    let mut k2: i32 = 0;
    let mut lanrm: i32 = 0;
    let mut lds: i32 = 0;
    let mut lscale: i32 = 0;
    let mut nb: i32 = 0;
    let mut nba: i32 = 0;
    let mut nbx: i32 = 0;
    let mut rhs: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut rscal: f64 = zero;
    let mut scal: f64 = zero;
    let mut scaloc: f64 = zero;
    let mut scamin: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut tmax: f64 = zero;
    let mut w_s: Fa<f64> = FortranArray::new(&vec![zero; (64) as usize], &[(64) as usize]);
    let w = &mut w_s;
    let mut xnrm_s: Fa<f64> = FortranArray::new(&vec![zero; (32) as usize], &[(32) as usize]);
    let xnrm = &mut xnrm_s;
    lwork = work.len() as i32;
    info = 0;
    upper = (uplo == Uplo::Upper);
    notran = (trans == Trans::NoTranspose);
    nounit = (diag == Diag::NonUnit);
    lquery = (lwork == -(1));
    nb = imax(8, ilaenv(1, "ZLATRS", "", n, n, -(1), -(1)));
    nb = imin(64, nb);
    nba = imax(1, (((n + nb) - 1) / nb));
    nbx = imax(1, (((nrhs + 32) - 1) / 32));
    lscale = (nba * imax(nba, imin(nrhs, 32)));
    lds = nba;
    lanrm = (nba * nba);
    awrk = lscale;
    if (imin(n, nrhs) == 0) {
        lwmin = 1;
    } else {
        lwmin = (lscale + lanrm);
    }
    work[1_i32] = fr(lwmin);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (!(nounit) && !(diag == Diag::Unit)) {
        info = -(3);
    } else if (!(normin) && !(!normin)) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (lda < imax(1, n)) {
        info = -(8);
    } else if (ldx < imax(1, n)) {
        info = -(10);
    } else if (!(lquery) && (lwork < lwmin)) {
        info = -(14);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        kk = lo_;
        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
            scale[kk] = one;
            kk += st_;
        }
    }
    if (imin(n, nrhs) == 0) {
        {
            return Ok(());
        }
    }
    bignum = dlamch(MachineParam::OverflowThreshold);
    smlnum = dlamch(MachineParam::SafeMin);
    if (nrhs < 2) {
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            let r_ = zlatrs(uplo, trans, diag, normin, n, a, lda, &mut w2_, cnorm)?;
            scale[1_i32] = r_;
            info = 0;
            vput_(
                x,
                (1 - 1 + (1 - 1) * (x.get_shape()[0] as i32)),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = zlatrs(uplo, trans, diag, true, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    tmax = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            j1 = (((j - 1) * nb) + 1);
            j2 = (imin((j * nb), n) + 1);
            if upper {
                ifirst = 1;
                ilast = (j - 1);
            } else {
                ifirst = (j + 1);
                ilast = nba;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (((i - 1) * nb) + 1);
                    i2 = (imin((i * nb), n) + 1);
                    if notran {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::Inf, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + i) + ((j - 1) * nba))] = anrm;
                    } else {
                        anrm = {
                            let w2_ld = (lda).max(1);
                            let w2_ = mwin(
                                a,
                                (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((a.len() as i32
                                        - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (j2 - j1)),
                                ),
                            );
                            let w4_n = (w.len() as i32 - 0).max(1);
                            let mut w4_ = vwin(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                            );
                            let w4_o = w4_.clone();
                            let r_ = zlange(Norm::One, (i2 - i1), (j2 - j1), &w2_, lda, &mut w4_);
                            vput_(
                                w,
                                0,
                                i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (j2 - j1)))),
                                &w4_,
                                &w4_o,
                            );
                            r_
                        };
                        work[((awrk + j) + ((i - 1) * nba))] = anrm;
                    }
                    tmax = fmax(tmax, anrm);
                    i += st_;
                }
            }
            j += st_;
        }
    }
    if !(tmax <= dlamch(MachineParam::OverflowThreshold)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let w2_n = (n).max(1);
                    let mut w2_ = vwin(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                    );
                    let w2_o = w2_.clone();
                    let r_ = zlatrs(uplo, trans, diag, false, n, a, lda, &mut w2_, cnorm)?;
                    scale[k] = r_;
                    info = 0;
                    vput_(
                        x,
                        (1 - 1 + (k - 1) * (x.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, (n))),
                        &w2_,
                        &w2_o,
                    );
                }
                k += st_;
            }
        }
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nbx, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            k1 = (((k - 1) * 32) + 1);
            k2 = (imin((k * 32), nrhs) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[(i + (kk * lds))] = one;
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            if notran {
                if upper {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                } else {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                }
            } else {
                if upper {
                    jfirst = 1;
                    jlast = nba;
                    jinc = 1;
                } else {
                    jfirst = nba;
                    jlast = 1;
                    jinc = -(1);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (jfirst, jlast, jinc);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    j1 = (((j - 1) * nb) + 1);
                    j2 = (imin((j * nb), n) + 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                        kk = lo_;
                        while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                            rhs = ((k1 + kk) - 1);
                            if (kk == 1) {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        false,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (j2 - j1)),
                                        ),
                                    );
                                    let w4_n = (j2 - j1).max(1);
                                    let mut w4_ = vwin(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                    );
                                    let w4_o = w4_.clone();
                                    let r_ = zlatrs(
                                        uplo,
                                        trans,
                                        diag,
                                        true,
                                        (j2 - j1),
                                        &w2_,
                                        lda,
                                        &mut w4_,
                                        cnorm,
                                    )?;
                                    scaloc = r_;
                                    info = 0;
                                    vput_(
                                        x,
                                        (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, (j2 - j1))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            xnrm[kk] = {
                                let w2_ld = (ldx).max(1);
                                let w2_ = mwin(
                                    x,
                                    (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(
                                        ((x.len() as i32
                                            - (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (1)),
                                    ),
                                );
                                let w4_n = (w.len() as i32 - 0).max(1);
                                let mut w4_ = vwin(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                );
                                let w4_o = w4_.clone();
                                let r_ = zlange(Norm::Inf, (j2 - j1), 1, &w2_, ldx, &mut w4_);
                                vput_(
                                    w,
                                    0,
                                    i32::min(w4_n, i32::max(1, i32::max((j2 - j1), (1)))),
                                    &w4_,
                                    &w4_o,
                                );
                                r_
                            };
                            if (scaloc == zero) {
                                scale[rhs] = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j1 - 1), 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = czero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (j2, n, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        x[(ii, kk)] = czero;
                                        ii += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                    ii = lo_;
                                    while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                        work[(ii + (kk * lds))] = one;
                                        ii += st_;
                                    }
                                }
                                scaloc = one;
                            } else if ((scaloc * work[(j + (kk * lds))]) == zero) {
                                scal = (work[(j + (kk * lds))] / smlnum);
                                scaloc = (scaloc * scal);
                                work[(j + (kk * lds))] = smlnum;
                                rscal = (one / scaloc);
                                if ((xnrm[kk] * rscal) <= bignum) {
                                    xnrm[kk] = (xnrm[kk] * rscal);
                                    {
                                        let w2_n = (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        zdscal((j2 - j1), rscal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((j2 - j1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                    scaloc = one;
                                } else {
                                    scale[rhs] = zero;
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            x[(ii, kk)] = czero;
                                            ii += st_;
                                        }
                                    }
                                    {
                                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                                        ii = lo_;
                                        while (st_ > 0 && ii <= hi_) || (st_ < 0 && ii >= hi_) {
                                            work[(ii + (kk * lds))] = one;
                                            ii += st_;
                                        }
                                    }
                                    scaloc = one;
                                }
                            }
                            scaloc = (scaloc * work[(j + (kk * lds))]);
                            work[(j + (kk * lds))] = scaloc;
                            kk += st_;
                        }
                    }
                    if notran {
                        if upper {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        } else {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        }
                    } else {
                        if upper {
                            ifirst = (j + 1);
                            ilast = nba;
                            iinc = 1;
                        } else {
                            ifirst = (j - 1);
                            ilast = 1;
                            iinc = -(1);
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, iinc);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            i1 = (((i - 1) * nb) + 1);
                            i2 = (imin((i * nb), n) + 1);
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                                kk = lo_;
                                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                                    rhs = ((k1 + kk) - 1);
                                    scamin = fmin(work[(i + (kk * lds))], work[(j + (kk * lds))]);
                                    bnrm = {
                                        let w2_ld = (ldx).max(1);
                                        let w2_ = mwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(
                                                ((x.len() as i32
                                                    - (i1 - 1
                                                        + (rhs - 1) * (x.get_shape()[0] as i32)))
                                                    .max(1)
                                                    + w2_ld
                                                    - 1)
                                                    / w2_ld,
                                                i32::max(1, (1)),
                                            ),
                                        );
                                        let w4_n = (w.len() as i32 - 0).max(1);
                                        let mut w4_ = vwin(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                        );
                                        let w4_o = w4_.clone();
                                        let r_ =
                                            zlange(Norm::Inf, (i2 - i1), 1, &w2_, ldx, &mut w4_);
                                        vput_(
                                            w,
                                            0,
                                            i32::min(w4_n, i32::max(1, i32::max((i2 - i1), (1)))),
                                            &w4_,
                                            &w4_o,
                                        );
                                        r_
                                    };
                                    bnrm = (bnrm * (scamin / work[(i + (kk * lds))]));
                                    xnrm[kk] = (xnrm[kk] * (scamin / work[(j + (kk * lds))]));
                                    anrm = work[((awrk + i) + ((j - 1) * nba))];
                                    scaloc = {
                                        let r_ = dlarmm(anrm, xnrm[kk], bnrm);
                                        r_
                                    };
                                    scal = ((scamin / work[(i + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            zdscal((i2 - i1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((i2 - i1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(i + (kk * lds))] = (scamin * scaloc);
                                    }
                                    scal = ((scamin / work[(j + (kk * lds))]) * scaloc);
                                    if (scal != one) {
                                        {
                                            let w2_n =
                                                (1 + (((j2 - j1) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            zdscal((j2 - j1), scal, &mut w2_, 1);
                                            vput_(
                                                x,
                                                (j1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(
                                                        1,
                                                        1 + ((j2 - j1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                        }
                                        work[(j + (kk * lds))] = (scamin * scaloc);
                                    }
                                    kk += st_;
                                }
                            }
                            if notran {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (i1 - 1 + (j1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::NoTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else if (trans == Trans::Transpose) {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::Transpose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_ld = (lda).max(1);
                                    let w2_ = mwin(
                                        a,
                                        (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((a.len() as i32
                                                - (j1 - 1 + (i1 - 1) * (a.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, i32::max((i2 - i1), (j2 - j1))),
                                        ),
                                    );
                                    let w4_ld = (ldx).max(1);
                                    let w4_ = mwin(
                                        x,
                                        (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w4_ld,
                                        i32::min(
                                            ((x.len() as i32
                                                - (j1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                                .max(1)
                                                + w4_ld
                                                - 1)
                                                / w4_ld,
                                            i32::max(1, i32::max((k2 - k1), (j2 - j1))),
                                        ),
                                    );
                                    let (w6_ld, w6_c) = (
                                        (ldx).max(1),
                                        (((x.len() as i32
                                            - (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)))
                                            .max(1)
                                            + (ldx).max(1)
                                            - 1)
                                            / (ldx).max(1))
                                        .max(1),
                                    );
                                    let mut w6_ = mwin(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                    );
                                    let w6_o = w6_.clone();
                                    zgemm(
                                        Trans::ConjugateTranspose,
                                        Trans::NoTranspose,
                                        (i2 - i1),
                                        (k2 - k1),
                                        (j2 - j1),
                                        neg(cone),
                                        &w2_,
                                        lda,
                                        &w4_,
                                        ldx,
                                        cone,
                                        &mut w6_,
                                        ldx,
                                    )?;
                                    mput_(
                                        x,
                                        (i1 - 1 + (k1 - 1) * (x.get_shape()[0] as i32)),
                                        w6_ld,
                                        i32::min(w6_c, i32::max(1, (k2 - k1))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            }
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            scale[rhs] = fmin(scale[rhs], work[(i + (kk * lds))]);
                            i += st_;
                        }
                    }
                    kk += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (k2 - k1), 1);
                kk = lo_;
                while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                    rhs = ((k1 + kk) - 1);
                    if ((scale[rhs] != one) && (scale[rhs] != zero)) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nba, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                i1 = (((i - 1) * nb) + 1);
                                i2 = (imin((i * nb), n) + 1);
                                scal = (scale[rhs] / work[(i + (kk * lds))]);
                                if (scal != one) {
                                    {
                                        let w2_n = (1 + (((i2 - i1) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        zdscal((i2 - i1), scal, &mut w2_, 1);
                                        vput_(
                                            x,
                                            (i1 - 1 + (rhs - 1) * (x.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((i2 - i1) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                i += st_;
                            }
                        }
                    }
                    kk += st_;
                }
            }
            k += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
