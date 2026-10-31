//! Reduces a general band matrix to bidiagonal form: `gbbrd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces a general `m`-by-`n` band matrix `A` to real upper bidiagonal form `B` by an orthogonal (unitary) transformation `Q^H * A * P = B`, optionally forming `Q`, `P^H` and applying `Q^H` to a matrix `C`.
//!
//! # Arguments
//! `vect`, the band matrix `ab`, the outputs `d`, `e`, `q`, `pt`, `c` and `work` (plus `rwork` for the complex forms).
//!
//! # Errors
//! The dimension arguments.

#![allow(
    redundant_semicolons,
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
use num::complex::Complex;
use num::{One, Zero};

use crate::blas::rot::{crot, drot, srot, zrot};
use crate::blas::scal::{cscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::largv::{clargv, clartv, dlargv, dlartv, slargv, slartv, zlargv, zlartv};
use crate::lartg::{clartg, dlartg, slartg, zlartg};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;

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

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `sgbbrd`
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
pub fn sgbbrd(
    vect: BidiagVect,
    m: i32,
    n: i32,
    ncc: i32,
    kl: i32,
    ku: i32,
    mut ab: &mut Fa<f32>,
    ldab: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut q: &mut Fa<f32>,
    ldq: i32,
    mut pt: &mut Fa<f32>,
    ldpt: i32,
    mut c: &mut Fa<f32>,
    ldc: i32,
    mut work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut wantb: bool = false;
    let mut wantc: bool = false;
    let mut wantpt: bool = false;
    let mut wantq: bool = false;
    let mut i: i32 = 0;
    let mut inca: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut kb: i32 = 0;
    let mut kb1: i32 = 0;
    let mut kk: i32 = 0;
    let mut klm: i32 = 0;
    let mut klu1: i32 = 0;
    let mut kun: i32 = 0;
    let mut l: i32 = 0;
    let mut minmn: i32 = 0;
    let mut ml: i32 = 0;
    let mut ml0: i32 = 0;
    let mut mn: i32 = 0;
    let mut mu: i32 = 0;
    let mut mu0: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrt: i32 = 0;
    let mut ra: f32 = zero;
    let mut rb: f32 = zero;
    let mut rc: f32 = zero;
    let mut rs: f32 = zero;
    wantb = (vect == BidiagVect::Both);
    wantq = ((vect == BidiagVect::Q) || wantb);
    wantpt = ((vect == BidiagVect::P) || wantb);
    wantc = (ncc > 0);
    klu1 = ((kl + ku) + 1);
    info = 0;
    if ((!(wantq) && !(wantpt)) && !(vect == BidiagVect::None)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (ncc < 0) {
        info = -(4);
    } else if (kl < 0) {
        info = -(5);
    } else if (ku < 0) {
        info = -(6);
    } else if (ldab < klu1) {
        info = -(8);
    } else if ((ldq < 1) || (wantq && (ldq < imax(1, m)))) {
        info = -(12);
    } else if ((ldpt < 1) || (wantpt && (ldpt < imax(1, n)))) {
        info = -(14);
    } else if ((ldc < 1) || (wantc && (ldc < imax(1, m)))) {
        info = -(16);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if wantq {
        {
            slaset(None, m, m, zero, one, q, ldq);
        }
    }
    if wantpt {
        {
            slaset(None, n, n, zero, one, pt, ldpt);
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok(());
        }
    }
    minmn = imin(m, n);
    if ((kl + ku) > 1) {
        if (ku > 0) {
            ml0 = 1;
            mu0 = 2;
        } else {
            ml0 = 2;
            mu0 = 1;
        }
        mn = imax(m, n);
        klm = imin((m - 1), kl);
        kun = imin((n - 1), ku);
        kb = (klm + kun);
        kb1 = (kb + 1);
        inca = (kb1 * ldab);
        nr = 0;
        j1 = (klm + 2);
        j2 = (1 - kun);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ml = (klm + 1);
                mu = (kun + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    kk = lo_;
                    while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                        j1 = (j1 + kb);
                        j2 = (j2 + kb);
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, (j1 - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(work, ((mn + j1) - 1), w6_n);
                                let w6_o = w6_.clone();
                                slargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, (j1 - 1), w4_n, &w4_, &w4_o);
                                vput_(work, ((mn + j1) - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if ((((j2 - klm) + l) - 1) > n) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ = vwin(
                                            work,
                                            ((mn + j1) - 1),
                                            work.len() as i32 - ((mn + j1) - 1),
                                        );
                                        let w8_ =
                                            vwin(work, (j1 - 1), work.len() as i32 - (j1 - 1));
                                        slartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if (ml > ml0) {
                            if (ml <= ((m - i) + 1)) {
                                {
                                    let mut t1_ = work[(((mn + i) + ml) - 1)];
                                    let mut t2_ = work[((i + ml) - 1)];
                                    slartg(
                                        ab[(((ku + ml) - 1), i)],
                                        ab[((ku + ml), i)],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    work[(((mn + i) + ml) - 1)] = t1_;
                                    work[((i + ml) - 1)] = t2_;
                                }
                                ab[(((ku + ml) - 1), i)] = ra;
                                if (i < n) {
                                    {
                                        let w2_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        srot(
                                            imin(((ku + ml) - 2), (n - i)),
                                            &mut w2_,
                                            (ldab - 1),
                                            &mut w4_,
                                            (ldab - 1),
                                            work[(((mn + i) + ml) - 1)],
                                            work[((i + ml) - 1)],
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantq {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        srot(m, &mut w2_, 1, &mut w4_, 1, work[(mn + j)], work[j]);
                                        vput_(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if wantc {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w2_ = vwin(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w4_ = vwin(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        srot(
                                            ncc,
                                            &mut w2_,
                                            ldc,
                                            &mut w4_,
                                            ldc,
                                            work[(mn + j)],
                                            work[j],
                                        );
                                        vput_(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kun) > n) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kun)] = (work[j] * ab[(1_i32, (j + kun))]);
                                ab[(1_i32, (j + kun))] = (work[(mn + j)] * ab[(1_i32, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, ((j1 + kun) - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(work, (((mn + j1) + kun) - 1), w6_n);
                                let w6_o = w6_.clone();
                                slargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, ((j1 + kun) - 1), w4_n, &w4_, &w4_o);
                                vput_(work, (((mn + j1) + kun) - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if (((j2 + l) - 1) > m) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ = vwin(
                                            work,
                                            (((mn + j1) + kun) - 1),
                                            work.len() as i32 - (((mn + j1) + kun) - 1),
                                        );
                                        let w8_ = vwin(
                                            work,
                                            ((j1 + kun) - 1),
                                            work.len() as i32 - ((j1 + kun) - 1),
                                        );
                                        slartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if ((ml == ml0) && (mu > mu0)) {
                            if (mu <= ((n - i) + 1)) {
                                {
                                    let mut t1_ = work[(((mn + i) + mu) - 1)];
                                    let mut t2_ = work[((i + mu) - 1)];
                                    slartg(
                                        ab[(((ku - mu) + 3), ((i + mu) - 2))],
                                        ab[(((ku - mu) + 2), ((i + mu) - 1))],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    work[(((mn + i) + mu) - 1)] = t1_;
                                    work[((i + mu) - 1)] = t2_;
                                }
                                ab[(((ku - mu) + 3), ((i + mu) - 2))] = ra;
                                {
                                    let w2_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w2_ = vwin(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    let w4_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w4_ = vwin(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                    );
                                    let w4_o = w4_.clone();
                                    srot(
                                        imin(((kl + mu) - 2), (m - i)),
                                        &mut w2_,
                                        1,
                                        &mut w4_,
                                        1,
                                        work[(((mn + i) + mu) - 1)],
                                        work[((i + mu) - 1)],
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantpt {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w2_ = vwin(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w4_ = vwin(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        srot(
                                            n,
                                            &mut w2_,
                                            ldpt,
                                            &mut w4_,
                                            ldpt,
                                            work[((mn + j) + kun)],
                                            work[(j + kun)],
                                        );
                                        vput_(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kb) > m) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kb)] = (work[(j + kun)] * ab[(klu1, (j + kun))]);
                                ab[(klu1, (j + kun))] =
                                    (work[((mn + j) + kun)] * ab[(klu1, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (ml > ml0) {
                            ml = (ml - 1);
                        } else {
                            mu = (mu - 1);
                        }
                        kk += st_;
                    }
                }
                i += st_;
            }
        }
    }
    if ((ku == 0) && (kl > 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin((m - 1), n), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    slartg(ab[(1_i32, i)], ab[(2_i32, i)], &mut rc, &mut rs, &mut ra);
                }
                d[i] = ra;
                if (i < n) {
                    e[i] = (rs * ab[(1_i32, (i + 1))]);
                    ab[(1_i32, (i + 1))] = (rc * ab[(1_i32, (i + 1))]);
                }
                if wantq {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(q, (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ =
                            vwin(q, (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        srot(m, &mut w2_, 1, &mut w4_, 1, rc, rs);
                        vput_(
                            q,
                            (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            q,
                            (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                if wantc {
                    {
                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w2_ = vwin(c, (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w4_ =
                            vwin(c, ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        srot(ncc, &mut w2_, ldc, &mut w4_, ldc, rc, rs);
                        vput_(
                            c,
                            (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            c,
                            ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                i += st_;
            }
        }
        if (m <= n) {
            d[m] = ab[(1_i32, m)];
        }
    } else if (ku > 0) {
        if (m < n) {
            rb = ab[(ku, (m + 1))];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (m, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        slartg(ab[((ku + 1), i)], rb, &mut rc, &mut rs, &mut ra);
                    }
                    d[i] = ra;
                    if (i > 1) {
                        rb = -(rs * ab[(ku, i)]);
                        e[(i - 1)] = (rc * ab[(ku, i)]);
                    }
                    if wantpt {
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w2_ =
                                vwin(pt, (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)), w2_n);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w4_ = vwin(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                            );
                            let w4_o = w4_.clone();
                            srot(n, &mut w2_, ldpt, &mut w4_, ldpt, rc, rs);
                            vput_(
                                pt,
                                (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                                &w2_,
                                &w2_o,
                            );
                            vput_(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    i += st_;
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (minmn - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    e[i] = ab[(ku, (i + 1))];
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    d[i] = ab[((ku + 1), i)];
                    i += st_;
                }
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (minmn - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                e[i] = zero;
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = ab[(1_i32, i)];
                i += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dgbbrd`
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
pub fn dgbbrd(
    vect: BidiagVect,
    m: i32,
    n: i32,
    ncc: i32,
    kl: i32,
    ku: i32,
    mut ab: &mut Fa<f64>,
    ldab: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut q: &mut Fa<f64>,
    ldq: i32,
    mut pt: &mut Fa<f64>,
    ldpt: i32,
    mut c: &mut Fa<f64>,
    ldc: i32,
    mut work: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut wantb: bool = false;
    let mut wantc: bool = false;
    let mut wantpt: bool = false;
    let mut wantq: bool = false;
    let mut i: i32 = 0;
    let mut inca: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut kb: i32 = 0;
    let mut kb1: i32 = 0;
    let mut kk: i32 = 0;
    let mut klm: i32 = 0;
    let mut klu1: i32 = 0;
    let mut kun: i32 = 0;
    let mut l: i32 = 0;
    let mut minmn: i32 = 0;
    let mut ml: i32 = 0;
    let mut ml0: i32 = 0;
    let mut mn: i32 = 0;
    let mut mu: i32 = 0;
    let mut mu0: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrt: i32 = 0;
    let mut ra: f64 = zero;
    let mut rb: f64 = zero;
    let mut rc: f64 = zero;
    let mut rs: f64 = zero;
    wantb = (vect == BidiagVect::Both);
    wantq = ((vect == BidiagVect::Q) || wantb);
    wantpt = ((vect == BidiagVect::P) || wantb);
    wantc = (ncc > 0);
    klu1 = ((kl + ku) + 1);
    info = 0;
    if ((!(wantq) && !(wantpt)) && !(vect == BidiagVect::None)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (ncc < 0) {
        info = -(4);
    } else if (kl < 0) {
        info = -(5);
    } else if (ku < 0) {
        info = -(6);
    } else if (ldab < klu1) {
        info = -(8);
    } else if ((ldq < 1) || (wantq && (ldq < imax(1, m)))) {
        info = -(12);
    } else if ((ldpt < 1) || (wantpt && (ldpt < imax(1, n)))) {
        info = -(14);
    } else if ((ldc < 1) || (wantc && (ldc < imax(1, m)))) {
        info = -(16);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if wantq {
        {
            dlaset(None, m, m, zero, one, q, ldq);
        }
    }
    if wantpt {
        {
            dlaset(None, n, n, zero, one, pt, ldpt);
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok(());
        }
    }
    minmn = imin(m, n);
    if ((kl + ku) > 1) {
        if (ku > 0) {
            ml0 = 1;
            mu0 = 2;
        } else {
            ml0 = 2;
            mu0 = 1;
        }
        mn = imax(m, n);
        klm = imin((m - 1), kl);
        kun = imin((n - 1), ku);
        kb = (klm + kun);
        kb1 = (kb + 1);
        inca = (kb1 * ldab);
        nr = 0;
        j1 = (klm + 2);
        j2 = (1 - kun);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ml = (klm + 1);
                mu = (kun + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    kk = lo_;
                    while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                        j1 = (j1 + kb);
                        j2 = (j2 + kb);
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, (j1 - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(work, ((mn + j1) - 1), w6_n);
                                let w6_o = w6_.clone();
                                dlargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, (j1 - 1), w4_n, &w4_, &w4_o);
                                vput_(work, ((mn + j1) - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if ((((j2 - klm) + l) - 1) > n) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ = vwin(
                                            work,
                                            ((mn + j1) - 1),
                                            work.len() as i32 - ((mn + j1) - 1),
                                        );
                                        let w8_ =
                                            vwin(work, (j1 - 1), work.len() as i32 - (j1 - 1));
                                        dlartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if (ml > ml0) {
                            if (ml <= ((m - i) + 1)) {
                                {
                                    let mut t1_ = work[(((mn + i) + ml) - 1)];
                                    let mut t2_ = work[((i + ml) - 1)];
                                    dlartg(
                                        ab[(((ku + ml) - 1), i)],
                                        ab[((ku + ml), i)],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    work[(((mn + i) + ml) - 1)] = t1_;
                                    work[((i + ml) - 1)] = t2_;
                                }
                                ab[(((ku + ml) - 1), i)] = ra;
                                if (i < n) {
                                    {
                                        let w2_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        drot(
                                            imin(((ku + ml) - 2), (n - i)),
                                            &mut w2_,
                                            (ldab - 1),
                                            &mut w4_,
                                            (ldab - 1),
                                            work[(((mn + i) + ml) - 1)],
                                            work[((i + ml) - 1)],
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantq {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        drot(m, &mut w2_, 1, &mut w4_, 1, work[(mn + j)], work[j]);
                                        vput_(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if wantc {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w2_ = vwin(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w4_ = vwin(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        drot(
                                            ncc,
                                            &mut w2_,
                                            ldc,
                                            &mut w4_,
                                            ldc,
                                            work[(mn + j)],
                                            work[j],
                                        );
                                        vput_(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kun) > n) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kun)] = (work[j] * ab[(1_i32, (j + kun))]);
                                ab[(1_i32, (j + kun))] = (work[(mn + j)] * ab[(1_i32, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, ((j1 + kun) - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(work, (((mn + j1) + kun) - 1), w6_n);
                                let w6_o = w6_.clone();
                                dlargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, ((j1 + kun) - 1), w4_n, &w4_, &w4_o);
                                vput_(work, (((mn + j1) + kun) - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if (((j2 + l) - 1) > m) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ = vwin(
                                            work,
                                            (((mn + j1) + kun) - 1),
                                            work.len() as i32 - (((mn + j1) + kun) - 1),
                                        );
                                        let w8_ = vwin(
                                            work,
                                            ((j1 + kun) - 1),
                                            work.len() as i32 - ((j1 + kun) - 1),
                                        );
                                        dlartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if ((ml == ml0) && (mu > mu0)) {
                            if (mu <= ((n - i) + 1)) {
                                {
                                    let mut t1_ = work[(((mn + i) + mu) - 1)];
                                    let mut t2_ = work[((i + mu) - 1)];
                                    dlartg(
                                        ab[(((ku - mu) + 3), ((i + mu) - 2))],
                                        ab[(((ku - mu) + 2), ((i + mu) - 1))],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    work[(((mn + i) + mu) - 1)] = t1_;
                                    work[((i + mu) - 1)] = t2_;
                                }
                                ab[(((ku - mu) + 3), ((i + mu) - 2))] = ra;
                                {
                                    let w2_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w2_ = vwin(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    let w4_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w4_ = vwin(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                    );
                                    let w4_o = w4_.clone();
                                    drot(
                                        imin(((kl + mu) - 2), (m - i)),
                                        &mut w2_,
                                        1,
                                        &mut w4_,
                                        1,
                                        work[(((mn + i) + mu) - 1)],
                                        work[((i + mu) - 1)],
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantpt {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w2_ = vwin(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w4_ = vwin(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        drot(
                                            n,
                                            &mut w2_,
                                            ldpt,
                                            &mut w4_,
                                            ldpt,
                                            work[((mn + j) + kun)],
                                            work[(j + kun)],
                                        );
                                        vput_(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kb) > m) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kb)] = (work[(j + kun)] * ab[(klu1, (j + kun))]);
                                ab[(klu1, (j + kun))] =
                                    (work[((mn + j) + kun)] * ab[(klu1, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (ml > ml0) {
                            ml = (ml - 1);
                        } else {
                            mu = (mu - 1);
                        }
                        kk += st_;
                    }
                }
                i += st_;
            }
        }
    }
    if ((ku == 0) && (kl > 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin((m - 1), n), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    dlartg(ab[(1_i32, i)], ab[(2_i32, i)], &mut rc, &mut rs, &mut ra);
                }
                d[i] = ra;
                if (i < n) {
                    e[i] = (rs * ab[(1_i32, (i + 1))]);
                    ab[(1_i32, (i + 1))] = (rc * ab[(1_i32, (i + 1))]);
                }
                if wantq {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(q, (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ =
                            vwin(q, (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        drot(m, &mut w2_, 1, &mut w4_, 1, rc, rs);
                        vput_(
                            q,
                            (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            q,
                            (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                if wantc {
                    {
                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w2_ = vwin(c, (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w4_ =
                            vwin(c, ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        drot(ncc, &mut w2_, ldc, &mut w4_, ldc, rc, rs);
                        vput_(
                            c,
                            (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            c,
                            ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                i += st_;
            }
        }
        if (m <= n) {
            d[m] = ab[(1_i32, m)];
        }
    } else if (ku > 0) {
        if (m < n) {
            rb = ab[(ku, (m + 1))];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (m, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        dlartg(ab[((ku + 1), i)], rb, &mut rc, &mut rs, &mut ra);
                    }
                    d[i] = ra;
                    if (i > 1) {
                        rb = -(rs * ab[(ku, i)]);
                        e[(i - 1)] = (rc * ab[(ku, i)]);
                    }
                    if wantpt {
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w2_ =
                                vwin(pt, (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)), w2_n);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w4_ = vwin(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                            );
                            let w4_o = w4_.clone();
                            drot(n, &mut w2_, ldpt, &mut w4_, ldpt, rc, rs);
                            vput_(
                                pt,
                                (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                                &w2_,
                                &w2_o,
                            );
                            vput_(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    i += st_;
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (minmn - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    e[i] = ab[(ku, (i + 1))];
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    d[i] = ab[((ku + 1), i)];
                    i += st_;
                }
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (minmn - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                e[i] = zero;
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                d[i] = ab[(1_i32, i)];
                i += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `cgbbrd`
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
pub fn cgbbrd(
    vect: BidiagVect,
    m: i32,
    n: i32,
    ncc: i32,
    kl: i32,
    ku: i32,
    mut ab: &mut Fa<Complex<f32>>,
    ldab: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut q: &mut Fa<Complex<f32>>,
    ldq: i32,
    mut pt: &mut Fa<Complex<f32>>,
    ldpt: i32,
    mut c: &mut Fa<Complex<f32>>,
    ldc: i32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut wantb: bool = false;
    let mut wantc: bool = false;
    let mut wantpt: bool = false;
    let mut wantq: bool = false;
    let mut i: i32 = 0;
    let mut inca: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut kb: i32 = 0;
    let mut kb1: i32 = 0;
    let mut kk: i32 = 0;
    let mut klm: i32 = 0;
    let mut klu1: i32 = 0;
    let mut kun: i32 = 0;
    let mut l: i32 = 0;
    let mut minmn: i32 = 0;
    let mut ml: i32 = 0;
    let mut ml0: i32 = 0;
    let mut mu: i32 = 0;
    let mut mu0: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrt: i32 = 0;
    let mut abst: f32 = zero;
    let mut rc: f32 = zero;
    let mut ra: Complex<f32> = czero;
    let mut rb: Complex<f32> = czero;
    let mut rs: Complex<f32> = czero;
    let mut t_: Complex<f32> = czero;
    wantb = (vect == BidiagVect::Both);
    wantq = ((vect == BidiagVect::Q) || wantb);
    wantpt = ((vect == BidiagVect::P) || wantb);
    wantc = (ncc > 0);
    klu1 = ((kl + ku) + 1);
    info = 0;
    if ((!(wantq) && !(wantpt)) && !(vect == BidiagVect::None)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (ncc < 0) {
        info = -(4);
    } else if (kl < 0) {
        info = -(5);
    } else if (ku < 0) {
        info = -(6);
    } else if (ldab < klu1) {
        info = -(8);
    } else if ((ldq < 1) || (wantq && (ldq < imax(1, m)))) {
        info = -(12);
    } else if ((ldpt < 1) || (wantpt && (ldpt < imax(1, n)))) {
        info = -(14);
    } else if ((ldc < 1) || (wantc && (ldc < imax(1, m)))) {
        info = -(16);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if wantq {
        {
            claset(None, m, m, czero, cone, q, ldq);
        }
    }
    if wantpt {
        {
            claset(None, n, n, czero, cone, pt, ldpt);
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok(());
        }
    }
    minmn = imin(m, n);
    if ((kl + ku) > 1) {
        if (ku > 0) {
            ml0 = 1;
            mu0 = 2;
        } else {
            ml0 = 2;
            mu0 = 1;
        }
        klm = imin((m - 1), kl);
        kun = imin((n - 1), ku);
        kb = (klm + kun);
        kb1 = (kb + 1);
        inca = (kb1 * ldab);
        nr = 0;
        j1 = (klm + 2);
        j2 = (1 - kun);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ml = (klm + 1);
                mu = (kun + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    kk = lo_;
                    while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                        j1 = (j1 + kb);
                        j2 = (j2 + kb);
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, (j1 - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(rwork, (j1 - 1), w6_n);
                                let w6_o = w6_.clone();
                                clargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, (j1 - 1), w4_n, &w4_, &w4_o);
                                vput_(rwork, (j1 - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if ((((j2 - klm) + l) - 1) > n) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ =
                                            vwin(rwork, (j1 - 1), rwork.len() as i32 - (j1 - 1));
                                        let w8_ =
                                            vwin(work, (j1 - 1), work.len() as i32 - (j1 - 1));
                                        clartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if (ml > ml0) {
                            if (ml <= ((m - i) + 1)) {
                                {
                                    let mut t1_ = rwork[((i + ml) - 1)];
                                    let mut t2_ = work[((i + ml) - 1)];
                                    clartg(
                                        ab[(((ku + ml) - 1), i)],
                                        ab[((ku + ml), i)],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    rwork[((i + ml) - 1)] = t1_;
                                    work[((i + ml) - 1)] = t2_;
                                }
                                ab[(((ku + ml) - 1), i)] = ra;
                                if (i < n) {
                                    {
                                        let w2_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        crot(
                                            imin(((ku + ml) - 2), (n - i)),
                                            &mut w2_,
                                            (ldab - 1),
                                            &mut w4_,
                                            (ldab - 1),
                                            rwork[((i + ml) - 1)],
                                            work[((i + ml) - 1)],
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantq {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        crot(
                                            m,
                                            &mut w2_,
                                            1,
                                            &mut w4_,
                                            1,
                                            rwork[j],
                                            (work[j]).conjugate(),
                                        );
                                        vput_(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if wantc {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w2_ = vwin(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w4_ = vwin(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        crot(ncc, &mut w2_, ldc, &mut w4_, ldc, rwork[j], work[j]);
                                        vput_(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kun) > n) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kun)] = (work[j] * ab[(1_i32, (j + kun))]);
                                ab[(1_i32, (j + kun))] =
                                    (T::from_real(rwork[j]) * ab[(1_i32, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, ((j1 + kun) - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(rwork, ((j1 + kun) - 1), w6_n);
                                let w6_o = w6_.clone();
                                clargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, ((j1 + kun) - 1), w4_n, &w4_, &w4_o);
                                vput_(rwork, ((j1 + kun) - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if (((j2 + l) - 1) > m) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ = vwin(
                                            rwork,
                                            ((j1 + kun) - 1),
                                            rwork.len() as i32 - ((j1 + kun) - 1),
                                        );
                                        let w8_ = vwin(
                                            work,
                                            ((j1 + kun) - 1),
                                            work.len() as i32 - ((j1 + kun) - 1),
                                        );
                                        clartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if ((ml == ml0) && (mu > mu0)) {
                            if (mu <= ((n - i) + 1)) {
                                {
                                    let mut t1_ = rwork[((i + mu) - 1)];
                                    let mut t2_ = work[((i + mu) - 1)];
                                    clartg(
                                        ab[(((ku - mu) + 3), ((i + mu) - 2))],
                                        ab[(((ku - mu) + 2), ((i + mu) - 1))],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    rwork[((i + mu) - 1)] = t1_;
                                    work[((i + mu) - 1)] = t2_;
                                }
                                ab[(((ku - mu) + 3), ((i + mu) - 2))] = ra;
                                {
                                    let w2_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w2_ = vwin(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    let w4_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w4_ = vwin(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                    );
                                    let w4_o = w4_.clone();
                                    crot(
                                        imin(((kl + mu) - 2), (m - i)),
                                        &mut w2_,
                                        1,
                                        &mut w4_,
                                        1,
                                        rwork[((i + mu) - 1)],
                                        work[((i + mu) - 1)],
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantpt {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w2_ = vwin(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w4_ = vwin(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        crot(
                                            n,
                                            &mut w2_,
                                            ldpt,
                                            &mut w4_,
                                            ldpt,
                                            rwork[(j + kun)],
                                            (work[(j + kun)]).conjugate(),
                                        );
                                        vput_(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kb) > m) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kb)] = (work[(j + kun)] * ab[(klu1, (j + kun))]);
                                ab[(klu1, (j + kun))] =
                                    (T::from_real(rwork[(j + kun)]) * ab[(klu1, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (ml > ml0) {
                            ml = (ml - 1);
                        } else {
                            mu = (mu - 1);
                        }
                        kk += st_;
                    }
                }
                i += st_;
            }
        }
    }
    if ((ku == 0) && (kl > 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin((m - 1), n), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    clartg(ab[(1_i32, i)], ab[(2_i32, i)], &mut rc, &mut rs, &mut ra);
                }
                ab[(1_i32, i)] = ra;
                if (i < n) {
                    ab[(2_i32, i)] = (rs * ab[(1_i32, (i + 1))]);
                    ab[(1_i32, (i + 1))] = (T::from_real(rc) * ab[(1_i32, (i + 1))]);
                }
                if wantq {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(q, (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ =
                            vwin(q, (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        crot(m, &mut w2_, 1, &mut w4_, 1, rc, (rs).conjugate());
                        vput_(
                            q,
                            (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            q,
                            (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                if wantc {
                    {
                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w2_ = vwin(c, (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w4_ =
                            vwin(c, ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        crot(ncc, &mut w2_, ldc, &mut w4_, ldc, rc, rs);
                        vput_(
                            c,
                            (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            c,
                            ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                i += st_;
            }
        }
    } else {
        if ((ku > 0) && (m < n)) {
            rb = ab[(ku, (m + 1))];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (m, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        clartg(ab[((ku + 1), i)], rb, &mut rc, &mut rs, &mut ra);
                    }
                    ab[((ku + 1), i)] = ra;
                    if (i > 1) {
                        rb = neg(((rs).conjugate() * ab[(ku, i)]));
                        ab[(ku, i)] = (T::from_real(rc) * ab[(ku, i)]);
                    }
                    if wantpt {
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w2_ =
                                vwin(pt, (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)), w2_n);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w4_ = vwin(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                            );
                            let w4_o = w4_.clone();
                            crot(n, &mut w2_, ldpt, &mut w4_, ldpt, rc, (rs).conjugate());
                            vput_(
                                pt,
                                (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                                &w2_,
                                &w2_o,
                            );
                            vput_(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    i += st_;
                }
            }
        }
    }
    t_ = ab[((ku + 1), 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            abst = t_.modulus();
            d[i] = abst;
            if (abst != zero) {
                t_ = t_.fortran_div(T::from_real(abst));
            } else {
                t_ = cone;
            }
            if wantq {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(q, (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    cscal(m, t_, &mut w2_, 1);
                    vput_(
                        q,
                        (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
            }
            if wantc {
                {
                    let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                    let mut w2_ = vwin(c, (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    cscal(ncc, (t_).conjugate(), &mut w2_, ldc);
                    vput_(
                        c,
                        (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
            }
            if (i < minmn) {
                if ((ku == 0) && (kl == 0)) {
                    e[i] = zero;
                    t_ = ab[(1_i32, (i + 1))];
                } else {
                    if (ku == 0) {
                        t_ = (ab[(2_i32, i)] * (t_).conjugate());
                    } else {
                        t_ = (ab[(ku, (i + 1))] * (t_).conjugate());
                    }
                    abst = t_.modulus();
                    e[i] = abst;
                    if (abst != zero) {
                        t_ = t_.fortran_div(T::from_real(abst));
                    } else {
                        t_ = cone;
                    }
                    if wantpt {
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w2_ = vwin(
                                pt,
                                ((i + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                            );
                            let w2_o = w2_.clone();
                            cscal(n, t_, &mut w2_, ldpt);
                            vput_(
                                pt,
                                ((i + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                    t_ = (ab[((ku + 1), (i + 1))] * (t_).conjugate());
                }
            }
            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zgbbrd`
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
pub fn zgbbrd(
    vect: BidiagVect,
    m: i32,
    n: i32,
    ncc: i32,
    kl: i32,
    ku: i32,
    mut ab: &mut Fa<Complex<f64>>,
    ldab: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut q: &mut Fa<Complex<f64>>,
    ldq: i32,
    mut pt: &mut Fa<Complex<f64>>,
    ldpt: i32,
    mut c: &mut Fa<Complex<f64>>,
    ldc: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut wantb: bool = false;
    let mut wantc: bool = false;
    let mut wantpt: bool = false;
    let mut wantq: bool = false;
    let mut i: i32 = 0;
    let mut inca: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut kb: i32 = 0;
    let mut kb1: i32 = 0;
    let mut kk: i32 = 0;
    let mut klm: i32 = 0;
    let mut klu1: i32 = 0;
    let mut kun: i32 = 0;
    let mut l: i32 = 0;
    let mut minmn: i32 = 0;
    let mut ml: i32 = 0;
    let mut ml0: i32 = 0;
    let mut mu: i32 = 0;
    let mut mu0: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrt: i32 = 0;
    let mut abst: f64 = zero;
    let mut rc: f64 = zero;
    let mut ra: Complex<f64> = czero;
    let mut rb: Complex<f64> = czero;
    let mut rs: Complex<f64> = czero;
    let mut t_: Complex<f64> = czero;
    wantb = (vect == BidiagVect::Both);
    wantq = ((vect == BidiagVect::Q) || wantb);
    wantpt = ((vect == BidiagVect::P) || wantb);
    wantc = (ncc > 0);
    klu1 = ((kl + ku) + 1);
    info = 0;
    if ((!(wantq) && !(wantpt)) && !(vect == BidiagVect::None)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (ncc < 0) {
        info = -(4);
    } else if (kl < 0) {
        info = -(5);
    } else if (ku < 0) {
        info = -(6);
    } else if (ldab < klu1) {
        info = -(8);
    } else if ((ldq < 1) || (wantq && (ldq < imax(1, m)))) {
        info = -(12);
    } else if ((ldpt < 1) || (wantpt && (ldpt < imax(1, n)))) {
        info = -(14);
    } else if ((ldc < 1) || (wantc && (ldc < imax(1, m)))) {
        info = -(16);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if wantq {
        {
            zlaset(None, m, m, czero, cone, q, ldq);
        }
    }
    if wantpt {
        {
            zlaset(None, n, n, czero, cone, pt, ldpt);
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok(());
        }
    }
    minmn = imin(m, n);
    if ((kl + ku) > 1) {
        if (ku > 0) {
            ml0 = 1;
            mu0 = 2;
        } else {
            ml0 = 2;
            mu0 = 1;
        }
        klm = imin((m - 1), kl);
        kun = imin((n - 1), ku);
        kb = (klm + kun);
        kb1 = (kb + 1);
        inca = (kb1 * ldab);
        nr = 0;
        j1 = (klm + 2);
        j2 = (1 - kun);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                ml = (klm + 1);
                mu = (kun + 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    kk = lo_;
                    while (st_ > 0 && kk <= hi_) || (st_ < 0 && kk >= hi_) {
                        j1 = (j1 + kb);
                        j2 = (j2 + kb);
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, (j1 - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(rwork, (j1 - 1), w6_n);
                                let w6_o = w6_.clone();
                                zlargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (klu1 - 1
                                        + (((j1 - klm) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, (j1 - 1), w4_n, &w4_, &w4_o);
                                vput_(rwork, (j1 - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if ((((j2 - klm) + l) - 1) > n) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ =
                                            vwin(rwork, (j1 - 1), rwork.len() as i32 - (j1 - 1));
                                        let w8_ =
                                            vwin(work, (j1 - 1), work.len() as i32 - (j1 - 1));
                                        zlartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((klu1 - l) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((klu1 - l) + 1) - 1
                                                + ((((j1 - klm) + l) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if (ml > ml0) {
                            if (ml <= ((m - i) + 1)) {
                                {
                                    let mut t1_ = rwork[((i + ml) - 1)];
                                    let mut t2_ = work[((i + ml) - 1)];
                                    zlartg(
                                        ab[(((ku + ml) - 1), i)],
                                        ab[((ku + ml), i)],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    rwork[((i + ml) - 1)] = t1_;
                                    work[((i + ml) - 1)] = t2_;
                                }
                                ab[(((ku + ml) - 1), i)] = ra;
                                if (i < n) {
                                    {
                                        let w2_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1
                                            + (((imin(((ku + ml) - 2), (n - i))) - 1)
                                                * i32::abs((ldab - 1))))
                                        .max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(
                                            imin(((ku + ml) - 2), (n - i)),
                                            &mut w2_,
                                            (ldab - 1),
                                            &mut w4_,
                                            (ldab - 1),
                                            rwork[((i + ml) - 1)],
                                            work[((i + ml) - 1)],
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 2) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (((ku + ml) - 1) - 1
                                                + ((i + 1) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantq {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(
                                            m,
                                            &mut w2_,
                                            1,
                                            &mut w4_,
                                            1,
                                            rwork[j],
                                            (work[j]).conjugate(),
                                        );
                                        vput_(
                                            q,
                                            (1 - 1 + ((j - 1) - 1) * (q.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            q,
                                            (1 - 1 + (j - 1) * (q.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if wantc {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w2_ = vwin(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                                        let mut w4_ = vwin(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(ncc, &mut w2_, ldc, &mut w4_, ldc, rwork[j], work[j]);
                                        vput_(
                                            c,
                                            ((j - 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            c,
                                            (j - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kun) > n) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kun)] = (work[j] * ab[(1_i32, (j + kun))]);
                                ab[(1_i32, (j + kun))] =
                                    (T::from_real(rwork[j]) * ab[(1_i32, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (nr > 0) {
                            {
                                let w2_n = (1 + (((nr) - 1) * (inca))).max(1);
                                let mut w2_ = vwin(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w4_ = vwin(work, ((j1 + kun) - 1), w4_n);
                                let w4_o = w4_.clone();
                                let w6_n = (1 + (((nr) - 1) * (kb1))).max(1);
                                let mut w6_ = vwin(rwork, ((j1 + kun) - 1), w6_n);
                                let w6_o = w6_.clone();
                                zlargv(nr, &mut w2_, inca, &mut w4_, kb1, &mut w6_, kb1);
                                vput_(
                                    ab,
                                    (1 - 1 + (((j1 + kun) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                    w2_n,
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(work, ((j1 + kun) - 1), w4_n, &w4_, &w4_o);
                                vput_(rwork, ((j1 + kun) - 1), w6_n, &w6_, &w6_o);
                            }
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                            l = lo_;
                            while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                                if (((j2 + l) - 1) > m) {
                                    nrt = (nr - 1);
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0) {
                                    {
                                        let w2_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w2_ = vwin(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((nrt) - 1) * (inca))).max(1);
                                        let mut w4_ = vwin(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        let w6_ = vwin(
                                            rwork,
                                            ((j1 + kun) - 1),
                                            rwork.len() as i32 - ((j1 + kun) - 1),
                                        );
                                        let w8_ = vwin(
                                            work,
                                            ((j1 + kun) - 1),
                                            work.len() as i32 - ((j1 + kun) - 1),
                                        );
                                        zlartv(
                                            nrt, &mut w2_, inca, &mut w4_, inca, &w6_, &w8_, kb1,
                                        );
                                        vput_(
                                            ab,
                                            ((l + 1) - 1
                                                + (((j1 + kun) - 1) - 1)
                                                    * (ab.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            ab,
                                            (l - 1 + ((j1 + kun) - 1) * (ab.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                }
                                l += st_;
                            }
                        }
                        if ((ml == ml0) && (mu > mu0)) {
                            if (mu <= ((n - i) + 1)) {
                                {
                                    let mut t1_ = rwork[((i + mu) - 1)];
                                    let mut t2_ = work[((i + mu) - 1)];
                                    zlartg(
                                        ab[(((ku - mu) + 3), ((i + mu) - 2))],
                                        ab[(((ku - mu) + 2), ((i + mu) - 1))],
                                        &mut t1_,
                                        &mut t2_,
                                        &mut ra,
                                    );
                                    rwork[((i + mu) - 1)] = t1_;
                                    work[((i + mu) - 1)] = t2_;
                                }
                                ab[(((ku - mu) + 3), ((i + mu) - 2))] = ra;
                                {
                                    let w2_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w2_ = vwin(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                    );
                                    let w2_o = w2_.clone();
                                    let w4_n = (1
                                        + (((imin(((kl + mu) - 2), (m - i))) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w4_ = vwin(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                    );
                                    let w4_o = w4_.clone();
                                    zrot(
                                        imin(((kl + mu) - 2), (m - i)),
                                        &mut w2_,
                                        1,
                                        &mut w4_,
                                        1,
                                        rwork[((i + mu) - 1)],
                                        work[((i + mu) - 1)],
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 4) - 1
                                            + (((i + mu) - 2) - 1) * (ab.get_shape()[0] as i32)),
                                        w2_n,
                                        &w2_,
                                        &w2_o,
                                    );
                                    vput_(
                                        ab,
                                        (((ku - mu) + 3) - 1
                                            + (((i + mu) - 1) - 1) * (ab.get_shape()[0] as i32)),
                                        w4_n,
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            nr = (nr + 1);
                            j1 = (j1 - kb1);
                        }
                        if wantpt {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    {
                                        let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w2_ = vwin(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                                        let mut w4_ = vwin(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(
                                            n,
                                            &mut w2_,
                                            ldpt,
                                            &mut w4_,
                                            ldpt,
                                            rwork[(j + kun)],
                                            (work[(j + kun)]).conjugate(),
                                        );
                                        vput_(
                                            pt,
                                            (((j + kun) - 1) - 1
                                                + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w2_n,
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            pt,
                                            ((j + kun) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                            w4_n,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    j += st_;
                                }
                            }
                        }
                        if ((j2 + kb) > m) {
                            nr = (nr - 1);
                            j2 = (j2 - kb1);
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (j1, j2, kb1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                work[(j + kb)] = (work[(j + kun)] * ab[(klu1, (j + kun))]);
                                ab[(klu1, (j + kun))] =
                                    (T::from_real(rwork[(j + kun)]) * ab[(klu1, (j + kun))]);
                                j += st_;
                            }
                        }
                        if (ml > ml0) {
                            ml = (ml - 1);
                        } else {
                            mu = (mu - 1);
                        }
                        kk += st_;
                    }
                }
                i += st_;
            }
        }
    }
    if ((ku == 0) && (kl > 0)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin((m - 1), n), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    zlartg(ab[(1_i32, i)], ab[(2_i32, i)], &mut rc, &mut rs, &mut ra);
                }
                ab[(1_i32, i)] = ra;
                if (i < n) {
                    ab[(2_i32, i)] = (rs * ab[(1_i32, (i + 1))]);
                    ab[(1_i32, (i + 1))] = (T::from_real(rc) * ab[(1_i32, (i + 1))]);
                }
                if wantq {
                    {
                        let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(q, (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ =
                            vwin(q, (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        zrot(m, &mut w2_, 1, &mut w4_, 1, rc, (rs).conjugate());
                        vput_(
                            q,
                            (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            q,
                            (1 - 1 + ((i + 1) - 1) * (q.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                if wantc {
                    {
                        let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w2_ = vwin(c, (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w2_n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                        let mut w4_ =
                            vwin(c, ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w4_n);
                        let w4_o = w4_.clone();
                        zrot(ncc, &mut w2_, ldc, &mut w4_, ldc, rc, rs);
                        vput_(
                            c,
                            (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w2_n,
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            c,
                            ((i + 1) - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                            w4_n,
                            &w4_,
                            &w4_o,
                        );
                    }
                }
                i += st_;
            }
        }
    } else {
        if ((ku > 0) && (m < n)) {
            rb = ab[(ku, (m + 1))];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (m, 1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        zlartg(ab[((ku + 1), i)], rb, &mut rc, &mut rs, &mut ra);
                    }
                    ab[((ku + 1), i)] = ra;
                    if (i > 1) {
                        rb = neg(((rs).conjugate() * ab[(ku, i)]));
                        ab[(ku, i)] = (T::from_real(rc) * ab[(ku, i)]);
                    }
                    if wantpt {
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w2_ =
                                vwin(pt, (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)), w2_n);
                            let w2_o = w2_.clone();
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w4_ = vwin(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                            );
                            let w4_o = w4_.clone();
                            zrot(n, &mut w2_, ldpt, &mut w4_, ldpt, rc, (rs).conjugate());
                            vput_(
                                pt,
                                (i - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                                &w2_,
                                &w2_o,
                            );
                            vput_(
                                pt,
                                ((m + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w4_n,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                    i += st_;
                }
            }
        }
    }
    t_ = ab[((ku + 1), 1_i32)];
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, minmn, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            abst = t_.modulus();
            d[i] = abst;
            if (abst != zero) {
                t_ = t_.fortran_div(T::from_real(abst));
            } else {
                t_ = cone;
            }
            if wantq {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(q, (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    zscal(m, t_, &mut w2_, 1);
                    vput_(
                        q,
                        (1 - 1 + (i - 1) * (q.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
            }
            if wantc {
                {
                    let w2_n = (1 + (((ncc) - 1) * i32::abs((ldc)))).max(1);
                    let mut w2_ = vwin(c, (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)), w2_n);
                    let w2_o = w2_.clone();
                    zscal(ncc, (t_).conjugate(), &mut w2_, ldc);
                    vput_(
                        c,
                        (i - 1 + (1 - 1) * (c.get_shape()[0] as i32)),
                        w2_n,
                        &w2_,
                        &w2_o,
                    );
                }
            }
            if (i < minmn) {
                if ((ku == 0) && (kl == 0)) {
                    e[i] = zero;
                    t_ = ab[(1_i32, (i + 1))];
                } else {
                    if (ku == 0) {
                        t_ = (ab[(2_i32, i)] * (t_).conjugate());
                    } else {
                        t_ = (ab[(ku, (i + 1))] * (t_).conjugate());
                    }
                    abst = t_.modulus();
                    e[i] = abst;
                    if (abst != zero) {
                        t_ = t_.fortran_div(T::from_real(abst));
                    } else {
                        t_ = cone;
                    }
                    if wantpt {
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((ldpt)))).max(1);
                            let mut w2_ = vwin(
                                pt,
                                ((i + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                            );
                            let w2_o = w2_.clone();
                            zscal(n, t_, &mut w2_, ldpt);
                            vput_(
                                pt,
                                ((i + 1) - 1 + (1 - 1) * (pt.get_shape()[0] as i32)),
                                w2_n,
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                    t_ = (ab[((ku + 1), (i + 1))] * (t_).conjugate());
                }
            }
            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
