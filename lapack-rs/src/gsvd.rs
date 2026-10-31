//! Generalized singular value decomposition: `tgsja`, `ggsvp3`, `ggsvd3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgsja` computes the generalized singular value decomposition of two real (complex) upper triangular (trapezoidal) matrices `A` and `B` by an iterative Jacobi-type procedure; `ggsvp3` reduces a pair `(A, B)` to the triangular form `tgsja` needs; `ggsvd3` computes the generalized SVD of a general pair using both.
//!
//! # Arguments
//! `jobu`, `jobv`, `jobq`: [`GsvdVec`]; the matrices, `alpha`, `beta`, `iwork`, `tau`, `work` (whose length is `lwork`).
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `tgsja`: `Ok((ncycle, info))`; `ggsvp3`: `Ok((k, l))`; `ggsvd3`: `Ok((k, l, info))`.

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

use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::rot::{crot, drot, srot, zrot};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::geqp3::{
    cgeqp3, cgeqp3_work_size, dgeqp3, dgeqp3_work_size, sgeqp3, sgeqp3_work_size, zgeqp3,
    zgeqp3_work_size,
};
use crate::geqr2::{cgeqr2, dgeqr2, sgeqr2, zgeqr2};
use crate::gerq2::{cgerq2, dgerq2, sgerq2, zgerq2};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lapmt::{clapmt, dlapmt, slapmt, zlapmt};
use crate::lartg::{dlartg, slartg};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::lasmall::{clags2, clapll, dlags2, dlapll, slags2, slapll, zlags2, zlapll};
use crate::options::*;
use crate::org2r::{cung2r, dorg2r, sorg2r, zung2r};
use crate::orm2r::{cunm2r, dorm2r, sorm2r, zunm2r};
use crate::ormrq::{cunmr2, dormr2, sormr2, zunmr2};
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

/// Real Single Precision implementation of `stgsja`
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
pub fn stgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    mut alpha: &mut Fa<f32>,
    mut beta: &mut Fa<f32>,
    mut u: &mut Fa<f32>,
    ldu: i32,
    mut v: &mut Fa<f32>,
    ldv: i32,
    mut q: &mut Fa<f32>,
    ldq: i32,
    mut work: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut hugenum: f32 = zero;
    let mut initq: bool = false;
    let mut initu: bool = false;
    let mut initv: bool = false;
    let mut upper: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut kcycle: i32 = 0;
    let mut a1: f32 = zero;
    let mut a2: f32 = zero;
    let mut a3: f32 = zero;
    let mut b1: f32 = zero;
    let mut b2: f32 = zero;
    let mut b3: f32 = zero;
    let mut csq: f32 = zero;
    let mut csu: f32 = zero;
    let mut csv: f32 = zero;
    let mut error: f32 = zero;
    let mut gamma: f32 = zero;
    let mut rwk: f32 = zero;
    let mut snq: f32 = zero;
    let mut snu: f32 = zero;
    let mut snv: f32 = zero;
    let mut ssmin: f32 = zero;
    hugenum = slamch(MachineParam::OverflowThreshold);
    initu = (jobu == GsvdVec::Identity);
    wantu = (initu || (jobu == GsvdVec::Compute));
    initv = (jobv == GsvdVec::Identity);
    wantv = (initv || (jobv == GsvdVec::Compute));
    initq = (jobq == GsvdVec::Identity);
    wantq = (initq || (jobq == GsvdVec::Compute));
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(18);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(20);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(22);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ncycle, info));
        }
    }
    if initu {
        {
            slaset(None, m, m, zero, one, u, ldu);
        }
    }
    if initv {
        {
            slaset(None, p, p, zero, one, v, ldv);
        }
    }
    if initq {
        {
            slaset(None, n, n, zero, one, q, ldq);
        }
    }
    upper = false;
    'l100: {
        'l50: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, 40, 1);
                kcycle = lo_;
                while (st_ > 0 && kcycle <= hi_) || (st_ < 0 && kcycle >= hi_) {
                    upper = !(upper);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), l, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    a1 = zero;
                                    a2 = zero;
                                    a3 = zero;
                                    if ((k + i) <= m) {
                                        a1 = a[((k + i), ((n - l) + i))];
                                    }
                                    if ((k + j) <= m) {
                                        a3 = a[((k + j), ((n - l) + j))];
                                    }
                                    b1 = b[(i, ((n - l) + i))];
                                    b3 = b[(j, ((n - l) + j))];
                                    if upper {
                                        if ((k + i) <= m) {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if ((k + j) <= m) {
                                            a2 = a[((k + j), ((n - l) + i))];
                                        }
                                        b2 = b[(j, ((n - l) + i))];
                                    }
                                    {
                                        let t_ = slags2(upper, a1, a2, a3, b1, b2, b3);
                                        csu = t_.0;
                                        snu = t_.1;
                                        csv = t_.2;
                                        snv = t_.3;
                                        csq = t_.4;
                                        snq = t_.5;
                                    }
                                    if ((k + j) <= m) {
                                        {
                                            let w2_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w2_ = swin(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w4_ = swin(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w4_o = w4_.clone();
                                            srot(
                                                l,
                                                &mut w2_,
                                                i32::signum(lda),
                                                &mut w4_,
                                                i32::signum(lda),
                                                csu,
                                                snu,
                                            );
                                            sput_(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w2_,
                                                &w2_o,
                                            );
                                            sput_(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w2_ = swin(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w4_ = swin(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w4_o = w4_.clone();
                                        srot(
                                            l,
                                            &mut w2_,
                                            i32::signum(ldb),
                                            &mut w4_,
                                            i32::signum(ldb),
                                            csv,
                                            snv,
                                        );
                                        sput_(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w2_,
                                            &w2_o,
                                        );
                                        sput_(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        srot(imin((k + l), m), &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        srot(l, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    if upper {
                                        if ((k + i) <= m) {
                                            a[((k + i), ((n - l) + j))] = zero;
                                        }
                                        b[(i, ((n - l) + j))] = zero;
                                    } else {
                                        if ((k + j) <= m) {
                                            a[((k + j), ((n - l) + i))] = zero;
                                        }
                                        b[(j, ((n - l) + i))] = zero;
                                    }
                                    if (wantu && ((k + j) <= m)) {
                                        {
                                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            srot(m, &mut w2_, 1, &mut w4_, 1, csu, snu);
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            srot(p, &mut w2_, 1, &mut w4_, 1, csv, snv);
                                            vput_(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            srot(n, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }

                                    j += st_;
                                }
                            }

                            i += st_;
                        }
                    }
                    if !(upper) {
                        error = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let w2_ = swin(
                                        a,
                                        ((k + i) - 1
                                            + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        lda,
                                    );
                                    scopy(((l - i) + 1), &w2_, i32::signum(lda), work, 1);
                                }
                                {
                                    let w2_ = swin(
                                        b,
                                        (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        ldb,
                                    );
                                    let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_o = w4_.clone();
                                    scopy(((l - i) + 1), &w2_, i32::signum(ldb), &mut w4_, 1);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    slapll(((l - i) + 1), work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if ((error).abs() <= fmin(tola, tolb)) {
                            break 'l50;
                        }
                    }

                    kcycle += st_;
                }
            }
            info = 1;
            break 'l100;
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = one;
                beta[i] = zero;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = a[((k + i), ((n - l) + i))];
                b1 = b[(i, ((n - l) + i))];
                gamma = (b1 / a1);
                if ((gamma <= hugenum) && (gamma >= -(hugenum))) {
                    if (gamma < zero) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w2_o = w2_.clone();
                            sscal(((l - i) + 1), -(one), &mut w2_, i32::signum(ldb));
                            sput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                                &w2_,
                                &w2_o,
                            );
                        }
                        if wantv {
                            {
                                let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(p, -(one), &mut w2_, 1);
                                vput_(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[(k + i)];
                        let mut t2_ = alpha[(k + i)];
                        slartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[(k + i)] = t1_;
                        alpha[(k + i)] = t2_;
                    }
                    if (alpha[(k + i)] >= beta[(k + i)]) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w2_ = swin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                            );
                            let w2_o = w2_.clone();
                            sscal(
                                ((l - i) + 1),
                                (one / alpha[(k + i)]),
                                &mut w2_,
                                i32::signum(lda),
                            );
                            sput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                                &w2_,
                                &w2_o,
                            );
                        }
                    } else {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w2_o = w2_.clone();
                            sscal(
                                ((l - i) + 1),
                                (one / beta[(k + i)]),
                                &mut w2_,
                                i32::signum(ldb),
                            );
                            sput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w4_ = swin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                            );
                            let w4_o = w4_.clone();
                            scopy(
                                ((l - i) + 1),
                                &w2_,
                                i32::signum(ldb),
                                &mut w4_,
                                i32::signum(lda),
                            );
                            sput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    alpha[(k + i)] = zero;
                    beta[(k + i)] = one;
                    {
                        let w2_ = swin(
                            b,
                            (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            ldb,
                        );
                        let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                        let mut w4_ = swin(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                        );
                        let w4_o = w4_.clone();
                        scopy(
                            ((l - i) + 1),
                            &w2_,
                            i32::signum(ldb),
                            &mut w4_,
                            i32::signum(lda),
                        );
                        sput_(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                            &w4_,
                            &w4_o,
                        );
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), (k + l), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = zero;
                beta[i] = one;

                i += st_;
            }
        }
        if ((k + l) < n) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (((k + l) + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    alpha[i] = zero;
                    beta[i] = zero;

                    i += st_;
                }
            }
        }
    }

    ncycle = kcycle;
    {
        return Ok((ncycle, info));
    }

    Ok((ncycle, info))
}

/// Real Double Precision implementation of `dtgsja`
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
pub fn dtgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    mut alpha: &mut Fa<f64>,
    mut beta: &mut Fa<f64>,
    mut u: &mut Fa<f64>,
    ldu: i32,
    mut v: &mut Fa<f64>,
    ldv: i32,
    mut q: &mut Fa<f64>,
    ldq: i32,
    mut work: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut hugenum: f64 = zero;
    let mut initq: bool = false;
    let mut initu: bool = false;
    let mut initv: bool = false;
    let mut upper: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut kcycle: i32 = 0;
    let mut a1: f64 = zero;
    let mut a2: f64 = zero;
    let mut a3: f64 = zero;
    let mut b1: f64 = zero;
    let mut b2: f64 = zero;
    let mut b3: f64 = zero;
    let mut csq: f64 = zero;
    let mut csu: f64 = zero;
    let mut csv: f64 = zero;
    let mut error: f64 = zero;
    let mut gamma: f64 = zero;
    let mut rwk: f64 = zero;
    let mut snq: f64 = zero;
    let mut snu: f64 = zero;
    let mut snv: f64 = zero;
    let mut ssmin: f64 = zero;
    hugenum = dlamch(MachineParam::OverflowThreshold);
    initu = (jobu == GsvdVec::Identity);
    wantu = (initu || (jobu == GsvdVec::Compute));
    initv = (jobv == GsvdVec::Identity);
    wantv = (initv || (jobv == GsvdVec::Compute));
    initq = (jobq == GsvdVec::Identity);
    wantq = (initq || (jobq == GsvdVec::Compute));
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(18);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(20);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(22);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ncycle, info));
        }
    }
    if initu {
        {
            dlaset(None, m, m, zero, one, u, ldu);
        }
    }
    if initv {
        {
            dlaset(None, p, p, zero, one, v, ldv);
        }
    }
    if initq {
        {
            dlaset(None, n, n, zero, one, q, ldq);
        }
    }
    upper = false;
    'l100: {
        'l50: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, 40, 1);
                kcycle = lo_;
                while (st_ > 0 && kcycle <= hi_) || (st_ < 0 && kcycle >= hi_) {
                    upper = !(upper);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), l, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    a1 = zero;
                                    a2 = zero;
                                    a3 = zero;
                                    if ((k + i) <= m) {
                                        a1 = a[((k + i), ((n - l) + i))];
                                    }
                                    if ((k + j) <= m) {
                                        a3 = a[((k + j), ((n - l) + j))];
                                    }
                                    b1 = b[(i, ((n - l) + i))];
                                    b3 = b[(j, ((n - l) + j))];
                                    if upper {
                                        if ((k + i) <= m) {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if ((k + j) <= m) {
                                            a2 = a[((k + j), ((n - l) + i))];
                                        }
                                        b2 = b[(j, ((n - l) + i))];
                                    }
                                    {
                                        let t_ = dlags2(upper, a1, a2, a3, b1, b2, b3);
                                        csu = t_.0;
                                        snu = t_.1;
                                        csv = t_.2;
                                        snv = t_.3;
                                        csq = t_.4;
                                        snq = t_.5;
                                    }
                                    if ((k + j) <= m) {
                                        {
                                            let w2_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w2_ = swin(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w4_ = swin(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w4_o = w4_.clone();
                                            drot(
                                                l,
                                                &mut w2_,
                                                i32::signum(lda),
                                                &mut w4_,
                                                i32::signum(lda),
                                                csu,
                                                snu,
                                            );
                                            sput_(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w2_,
                                                &w2_o,
                                            );
                                            sput_(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w2_ = swin(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w4_ = swin(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w4_o = w4_.clone();
                                        drot(
                                            l,
                                            &mut w2_,
                                            i32::signum(ldb),
                                            &mut w4_,
                                            i32::signum(ldb),
                                            csv,
                                            snv,
                                        );
                                        sput_(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w2_,
                                            &w2_o,
                                        );
                                        sput_(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        drot(imin((k + l), m), &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        drot(l, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    if upper {
                                        if ((k + i) <= m) {
                                            a[((k + i), ((n - l) + j))] = zero;
                                        }
                                        b[(i, ((n - l) + j))] = zero;
                                    } else {
                                        if ((k + j) <= m) {
                                            a[((k + j), ((n - l) + i))] = zero;
                                        }
                                        b[(j, ((n - l) + i))] = zero;
                                    }
                                    if (wantu && ((k + j) <= m)) {
                                        {
                                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            drot(m, &mut w2_, 1, &mut w4_, 1, csu, snu);
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            drot(p, &mut w2_, 1, &mut w4_, 1, csv, snv);
                                            vput_(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            drot(n, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }

                                    j += st_;
                                }
                            }

                            i += st_;
                        }
                    }
                    if !(upper) {
                        error = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let w2_ = swin(
                                        a,
                                        ((k + i) - 1
                                            + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        lda,
                                    );
                                    dcopy(((l - i) + 1), &w2_, i32::signum(lda), work, 1);
                                }
                                {
                                    let w2_ = swin(
                                        b,
                                        (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        ldb,
                                    );
                                    let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_o = w4_.clone();
                                    dcopy(((l - i) + 1), &w2_, i32::signum(ldb), &mut w4_, 1);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    dlapll(((l - i) + 1), work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if ((error).abs() <= fmin(tola, tolb)) {
                            break 'l50;
                        }
                    }

                    kcycle += st_;
                }
            }
            info = 1;
            break 'l100;
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = one;
                beta[i] = zero;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = a[((k + i), ((n - l) + i))];
                b1 = b[(i, ((n - l) + i))];
                gamma = (b1 / a1);
                if ((gamma <= hugenum) && (gamma >= -(hugenum))) {
                    if (gamma < zero) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w2_o = w2_.clone();
                            dscal(((l - i) + 1), -(one), &mut w2_, i32::signum(ldb));
                            sput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                                &w2_,
                                &w2_o,
                            );
                        }
                        if wantv {
                            {
                                let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(p, -(one), &mut w2_, 1);
                                vput_(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[(k + i)];
                        let mut t2_ = alpha[(k + i)];
                        dlartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[(k + i)] = t1_;
                        alpha[(k + i)] = t2_;
                    }
                    if (alpha[(k + i)] >= beta[(k + i)]) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w2_ = swin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                            );
                            let w2_o = w2_.clone();
                            dscal(
                                ((l - i) + 1),
                                (one / alpha[(k + i)]),
                                &mut w2_,
                                i32::signum(lda),
                            );
                            sput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                                &w2_,
                                &w2_o,
                            );
                        }
                    } else {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w2_o = w2_.clone();
                            dscal(
                                ((l - i) + 1),
                                (one / beta[(k + i)]),
                                &mut w2_,
                                i32::signum(ldb),
                            );
                            sput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w4_ = swin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                            );
                            let w4_o = w4_.clone();
                            dcopy(
                                ((l - i) + 1),
                                &w2_,
                                i32::signum(ldb),
                                &mut w4_,
                                i32::signum(lda),
                            );
                            sput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    alpha[(k + i)] = zero;
                    beta[(k + i)] = one;
                    {
                        let w2_ = swin(
                            b,
                            (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            ldb,
                        );
                        let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                        let mut w4_ = swin(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                        );
                        let w4_o = w4_.clone();
                        dcopy(
                            ((l - i) + 1),
                            &w2_,
                            i32::signum(ldb),
                            &mut w4_,
                            i32::signum(lda),
                        );
                        sput_(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                            &w4_,
                            &w4_o,
                        );
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), (k + l), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = zero;
                beta[i] = one;

                i += st_;
            }
        }
        if ((k + l) < n) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (((k + l) + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    alpha[i] = zero;
                    beta[i] = zero;

                    i += st_;
                }
            }
        }
    }

    ncycle = kcycle;
    {
        return Ok((ncycle, info));
    }

    Ok((ncycle, info))
}

/// Complex Single Precision implementation of `ctgsja`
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
pub fn ctgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    mut alpha: &mut Fa<f32>,
    mut beta: &mut Fa<f32>,
    mut u: &mut Fa<Complex<f32>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f32>>,
    ldv: i32,
    mut q: &mut Fa<Complex<f32>>,
    ldq: i32,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut hugenum: f32 = zero;
    let mut initq: bool = false;
    let mut initu: bool = false;
    let mut initv: bool = false;
    let mut upper: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut kcycle: i32 = 0;
    let mut a1: f32 = zero;
    let mut a3: f32 = zero;
    let mut b1: f32 = zero;
    let mut b3: f32 = zero;
    let mut csq: f32 = zero;
    let mut csu: f32 = zero;
    let mut csv: f32 = zero;
    let mut error: f32 = zero;
    let mut gamma: f32 = zero;
    let mut rwk: f32 = zero;
    let mut ssmin: f32 = zero;
    let mut a2: Complex<f32> = czero;
    let mut b2: Complex<f32> = czero;
    let mut snq: Complex<f32> = czero;
    let mut snu: Complex<f32> = czero;
    let mut snv: Complex<f32> = czero;
    hugenum = slamch(MachineParam::OverflowThreshold);
    initu = (jobu == GsvdVec::Identity);
    wantu = (initu || (jobu == GsvdVec::Compute));
    initv = (jobv == GsvdVec::Identity);
    wantv = (initv || (jobv == GsvdVec::Compute));
    initq = (jobq == GsvdVec::Identity);
    wantq = (initq || (jobq == GsvdVec::Compute));
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(18);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(20);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(22);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ncycle, info));
        }
    }
    if initu {
        {
            claset(None, m, m, czero, cone, u, ldu);
        }
    }
    if initv {
        {
            claset(None, p, p, czero, cone, v, ldv);
        }
    }
    if initq {
        {
            claset(None, n, n, czero, cone, q, ldq);
        }
    }
    upper = false;
    'l100: {
        'l50: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, 40, 1);
                kcycle = lo_;
                while (st_ > 0 && kcycle <= hi_) || (st_ < 0 && kcycle >= hi_) {
                    upper = !(upper);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), l, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    a1 = zero;
                                    a2 = czero;
                                    a3 = zero;
                                    if ((k + i) <= m) {
                                        a1 = (a[((k + i), ((n - l) + i))]).real_part();
                                    }
                                    if ((k + j) <= m) {
                                        a3 = (a[((k + j), ((n - l) + j))]).real_part();
                                    }
                                    b1 = (b[(i, ((n - l) + i))]).real_part();
                                    b3 = (b[(j, ((n - l) + j))]).real_part();
                                    if upper {
                                        if ((k + i) <= m) {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if ((k + j) <= m) {
                                            a2 = a[((k + j), ((n - l) + i))];
                                        }
                                        b2 = b[(j, ((n - l) + i))];
                                    }
                                    {
                                        let t_ = clags2(upper, a1, a2, a3, b1, b2, b3);
                                        csu = t_.0;
                                        snu = t_.1;
                                        csv = t_.2;
                                        snv = t_.3;
                                        csq = t_.4;
                                        snq = t_.5;
                                    }
                                    if ((k + j) <= m) {
                                        {
                                            let w2_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w2_ = swin(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w4_ = swin(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w4_o = w4_.clone();
                                            crot(
                                                l,
                                                &mut w2_,
                                                i32::signum(lda),
                                                &mut w4_,
                                                i32::signum(lda),
                                                csu,
                                                (snu).conjugate(),
                                            );
                                            sput_(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w2_,
                                                &w2_o,
                                            );
                                            sput_(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w2_ = swin(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w4_ = swin(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w4_o = w4_.clone();
                                        crot(
                                            l,
                                            &mut w2_,
                                            i32::signum(ldb),
                                            &mut w4_,
                                            i32::signum(ldb),
                                            csv,
                                            (snv).conjugate(),
                                        );
                                        sput_(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w2_,
                                            &w2_o,
                                        );
                                        sput_(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        crot(imin((k + l), m), &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        crot(l, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    if upper {
                                        if ((k + i) <= m) {
                                            a[((k + i), ((n - l) + j))] = czero;
                                        }
                                        b[(i, ((n - l) + j))] = czero;
                                    } else {
                                        if ((k + j) <= m) {
                                            a[((k + j), ((n - l) + i))] = czero;
                                        }
                                        b[(j, ((n - l) + i))] = czero;
                                    }
                                    if ((k + i) <= m) {
                                        a[((k + i), ((n - l) + i))] =
                                            T::from_real((a[((k + i), ((n - l) + i))]).real_part());
                                    }
                                    if ((k + j) <= m) {
                                        a[((k + j), ((n - l) + j))] =
                                            T::from_real((a[((k + j), ((n - l) + j))]).real_part());
                                    }
                                    b[(i, ((n - l) + i))] =
                                        T::from_real((b[(i, ((n - l) + i))]).real_part());
                                    b[(j, ((n - l) + j))] =
                                        T::from_real((b[(j, ((n - l) + j))]).real_part());
                                    if (wantu && ((k + j) <= m)) {
                                        {
                                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            crot(m, &mut w2_, 1, &mut w4_, 1, csu, snu);
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            crot(p, &mut w2_, 1, &mut w4_, 1, csv, snv);
                                            vput_(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            crot(n, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }

                                    j += st_;
                                }
                            }

                            i += st_;
                        }
                    }
                    if !(upper) {
                        error = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let w2_ = swin(
                                        a,
                                        ((k + i) - 1
                                            + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        lda,
                                    );
                                    ccopy(((l - i) + 1), &w2_, i32::signum(lda), work, 1);
                                }
                                {
                                    let w2_ = swin(
                                        b,
                                        (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        ldb,
                                    );
                                    let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_o = w4_.clone();
                                    ccopy(((l - i) + 1), &w2_, i32::signum(ldb), &mut w4_, 1);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    clapll(((l - i) + 1), work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if ((error).abs() <= fmin(tola, tolb)) {
                            break 'l50;
                        }
                    }

                    kcycle += st_;
                }
            }
            info = 1;
            break 'l100;
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = one;
                beta[i] = zero;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = (a[((k + i), ((n - l) + i))]).real_part();
                b1 = (b[(i, ((n - l) + i))]).real_part();
                gamma = (b1 / a1);
                if ((gamma <= hugenum) && (gamma >= -(hugenum))) {
                    if (gamma < zero) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((l - i) + 1), -(one), &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        if wantv {
                            {
                                let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                csscal(p, -(one), &mut w2_, 1);
                                vput_(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[(k + i)];
                        let mut t2_ = alpha[(k + i)];
                        slartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[(k + i)] = t1_;
                        alpha[(k + i)] = t2_;
                    }
                    if (alpha[(k + i)] >= beta[(k + i)]) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((lda))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((l - i) + 1), (one / alpha[(k + i)]), &mut w2_, lda);
                            vput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((lda))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                    } else {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((l - i) + 1), (one / beta[(k + i)]), &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w4_ = swin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                            );
                            let w4_o = w4_.clone();
                            ccopy(
                                ((l - i) + 1),
                                &w2_,
                                i32::signum(ldb),
                                &mut w4_,
                                i32::signum(lda),
                            );
                            sput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    alpha[(k + i)] = zero;
                    beta[(k + i)] = one;
                    {
                        let w2_ = swin(
                            b,
                            (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            ldb,
                        );
                        let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                        let mut w4_ = swin(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                        );
                        let w4_o = w4_.clone();
                        ccopy(
                            ((l - i) + 1),
                            &w2_,
                            i32::signum(ldb),
                            &mut w4_,
                            i32::signum(lda),
                        );
                        sput_(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                            &w4_,
                            &w4_o,
                        );
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), (k + l), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = zero;
                beta[i] = one;

                i += st_;
            }
        }
        if ((k + l) < n) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (((k + l) + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    alpha[i] = zero;
                    beta[i] = zero;

                    i += st_;
                }
            }
        }
    }

    ncycle = kcycle;
    {
        return Ok((ncycle, info));
    }

    Ok((ncycle, info))
}

/// Complex Double Precision implementation of `ztgsja`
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
pub fn ztgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    mut alpha: &mut Fa<f64>,
    mut beta: &mut Fa<f64>,
    mut u: &mut Fa<Complex<f64>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f64>>,
    ldv: i32,
    mut q: &mut Fa<Complex<f64>>,
    ldq: i32,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut hugenum: f64 = zero;
    let mut initq: bool = false;
    let mut initu: bool = false;
    let mut initv: bool = false;
    let mut upper: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut kcycle: i32 = 0;
    let mut a1: f64 = zero;
    let mut a3: f64 = zero;
    let mut b1: f64 = zero;
    let mut b3: f64 = zero;
    let mut csq: f64 = zero;
    let mut csu: f64 = zero;
    let mut csv: f64 = zero;
    let mut error: f64 = zero;
    let mut gamma: f64 = zero;
    let mut rwk: f64 = zero;
    let mut ssmin: f64 = zero;
    let mut a2: Complex<f64> = czero;
    let mut b2: Complex<f64> = czero;
    let mut snq: Complex<f64> = czero;
    let mut snu: Complex<f64> = czero;
    let mut snv: Complex<f64> = czero;
    hugenum = dlamch(MachineParam::OverflowThreshold);
    initu = (jobu == GsvdVec::Identity);
    wantu = (initu || (jobu == GsvdVec::Compute));
    initv = (jobv == GsvdVec::Identity);
    wantv = (initv || (jobv == GsvdVec::Compute));
    initq = (jobq == GsvdVec::Identity);
    wantq = (initq || (jobq == GsvdVec::Compute));
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(18);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(20);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(22);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ncycle, info));
        }
    }
    if initu {
        {
            zlaset(None, m, m, czero, cone, u, ldu);
        }
    }
    if initv {
        {
            zlaset(None, p, p, czero, cone, v, ldv);
        }
    }
    if initq {
        {
            zlaset(None, n, n, czero, cone, q, ldq);
        }
    }
    upper = false;
    'l100: {
        'l50: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, 40, 1);
                kcycle = lo_;
                while (st_ > 0 && kcycle <= hi_) || (st_ < 0 && kcycle >= hi_) {
                    upper = !(upper);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), l, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    a1 = zero;
                                    a2 = czero;
                                    a3 = zero;
                                    if ((k + i) <= m) {
                                        a1 = (a[((k + i), ((n - l) + i))]).real_part();
                                    }
                                    if ((k + j) <= m) {
                                        a3 = (a[((k + j), ((n - l) + j))]).real_part();
                                    }
                                    b1 = (b[(i, ((n - l) + i))]).real_part();
                                    b3 = (b[(j, ((n - l) + j))]).real_part();
                                    if upper {
                                        if ((k + i) <= m) {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if ((k + j) <= m) {
                                            a2 = a[((k + j), ((n - l) + i))];
                                        }
                                        b2 = b[(j, ((n - l) + i))];
                                    }
                                    {
                                        let t_ = zlags2(upper, a1, a2, a3, b1, b2, b3);
                                        csu = t_.0;
                                        snu = t_.1;
                                        csv = t_.2;
                                        snv = t_.3;
                                        csq = t_.4;
                                        snq = t_.5;
                                    }
                                    if ((k + j) <= m) {
                                        {
                                            let w2_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w2_ = swin(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((l) - 1) * i32::abs((lda)))).max(1);
                                            let mut w4_ = swin(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                            );
                                            let w4_o = w4_.clone();
                                            zrot(
                                                l,
                                                &mut w2_,
                                                i32::signum(lda),
                                                &mut w4_,
                                                i32::signum(lda),
                                                csu,
                                                (snu).conjugate(),
                                            );
                                            sput_(
                                                a,
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w2_,
                                                &w2_o,
                                            );
                                            sput_(
                                                a,
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                l,
                                                lda,
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w2_ = swin(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((ldb)))).max(1);
                                        let mut w4_ = swin(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(
                                            l,
                                            &mut w2_,
                                            i32::signum(ldb),
                                            &mut w4_,
                                            i32::signum(ldb),
                                            csv,
                                            (snv).conjugate(),
                                        );
                                        sput_(
                                            b,
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w2_,
                                            &w2_o,
                                        );
                                        sput_(
                                            b,
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            l,
                                            ldb,
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n =
                                            (1 + (((imin((k + l), m)) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(imin((k + l), m), &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            a,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(
                                                    1,
                                                    1 + ((imin((k + l), m)) - 1) * i32::abs((1)),
                                                ),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w2_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w2_o = w2_.clone();
                                        let w4_n = (1 + (((l) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        zrot(l, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w2_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w2_,
                                            &w2_o,
                                        );
                                        vput_(
                                            b,
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((l) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    if upper {
                                        if ((k + i) <= m) {
                                            a[((k + i), ((n - l) + j))] = czero;
                                        }
                                        b[(i, ((n - l) + j))] = czero;
                                    } else {
                                        if ((k + j) <= m) {
                                            a[((k + j), ((n - l) + i))] = czero;
                                        }
                                        b[(j, ((n - l) + i))] = czero;
                                    }
                                    if ((k + i) <= m) {
                                        a[((k + i), ((n - l) + i))] =
                                            T::from_real((a[((k + i), ((n - l) + i))]).real_part());
                                    }
                                    if ((k + j) <= m) {
                                        a[((k + j), ((n - l) + j))] =
                                            T::from_real((a[((k + j), ((n - l) + j))]).real_part());
                                    }
                                    b[(i, ((n - l) + i))] =
                                        T::from_real((b[(i, ((n - l) + i))]).real_part());
                                    b[(j, ((n - l) + j))] =
                                        T::from_real((b[(j, ((n - l) + j))]).real_part());
                                    if (wantu && ((k + j) <= m)) {
                                        {
                                            let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            zrot(m, &mut w2_, 1, &mut w4_, 1, csu, snu);
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                u,
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            zrot(p, &mut w2_, 1, &mut w4_, 1, csv, snv);
                                            vput_(
                                                v,
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                v,
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((p) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w2_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w2_o = w2_.clone();
                                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            zrot(n, &mut w2_, 1, &mut w4_, 1, csq, snq);
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w2_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w2_,
                                                &w2_o,
                                            );
                                            vput_(
                                                q,
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }

                                    j += st_;
                                }
                            }

                            i += st_;
                        }
                    }
                    if !(upper) {
                        error = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let w2_ = swin(
                                        a,
                                        ((k + i) - 1
                                            + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        lda,
                                    );
                                    zcopy(((l - i) + 1), &w2_, i32::signum(lda), work, 1);
                                }
                                {
                                    let w2_ = swin(
                                        b,
                                        (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        ((l - i) + 1),
                                        ldb,
                                    );
                                    let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_o = w4_.clone();
                                    zcopy(((l - i) + 1), &w2_, i32::signum(ldb), &mut w4_, 1);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w4_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    zlapll(((l - i) + 1), work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        ((l + 1) - 1),
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((1))),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if ((error).abs() <= fmin(tola, tolb)) {
                            break 'l50;
                        }
                    }

                    kcycle += st_;
                }
            }
            info = 1;
            break 'l100;
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = one;
                beta[i] = zero;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, (m - k)), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = (a[((k + i), ((n - l) + i))]).real_part();
                b1 = (b[(i, ((n - l) + i))]).real_part();
                gamma = (b1 / a1);
                if ((gamma <= hugenum) && (gamma >= -(hugenum))) {
                    if (gamma < zero) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((l - i) + 1), -(one), &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        if wantv {
                            {
                                let w2_n = (1 + (((p) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                zdscal(p, -(one), &mut w2_, 1);
                                vput_(
                                    v,
                                    (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((p) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[(k + i)];
                        let mut t2_ = alpha[(k + i)];
                        dlartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[(k + i)] = t1_;
                        alpha[(k + i)] = t2_;
                    }
                    if (alpha[(k + i)] >= beta[(k + i)]) {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w2_ = vwin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((lda))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((l - i) + 1), (one / alpha[(k + i)]), &mut w2_, lda);
                            vput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((lda))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                    } else {
                        {
                            let w2_n = (1 + ((((l - i) + 1) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((l - i) + 1), (one / beta[(k + i)]), &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs((ldb))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let w2_ = swin(
                                b,
                                (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                ldb,
                            );
                            let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                            let mut w4_ = swin(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                            );
                            let w4_o = w4_.clone();
                            zcopy(
                                ((l - i) + 1),
                                &w2_,
                                i32::signum(ldb),
                                &mut w4_,
                                i32::signum(lda),
                            );
                            sput_(
                                a,
                                ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                ((l - i) + 1),
                                lda,
                                &w4_,
                                &w4_o,
                            );
                        }
                    }
                } else {
                    alpha[(k + i)] = zero;
                    beta[(k + i)] = one;
                    {
                        let w2_ = swin(
                            b,
                            (i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            ldb,
                        );
                        let w4_n = (1 + ((((l - i) + 1) - 1) * i32::abs((lda)))).max(1);
                        let mut w4_ = swin(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                        );
                        let w4_o = w4_.clone();
                        zcopy(
                            ((l - i) + 1),
                            &w2_,
                            i32::signum(ldb),
                            &mut w4_,
                            i32::signum(lda),
                        );
                        sput_(
                            a,
                            ((k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                            ((l - i) + 1),
                            lda,
                            &w4_,
                            &w4_o,
                        );
                    }
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), (k + l), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                alpha[i] = zero;
                beta[i] = one;

                i += st_;
            }
        }
        if ((k + l) < n) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (((k + l) + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    alpha[i] = zero;
                    beta[i] = zero;

                    i += st_;
                }
            }
        }
    }

    ncycle = kcycle;
    {
        return Ok((ncycle, info));
    }

    Ok((ncycle, info))
}

/// Real Single Precision implementation of `sggsvp3`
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
pub fn sggsvp3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    lda: i32,
    ldb: i32,
    tola: f32,
    tolb: f32,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut tau_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = sgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi(work[1_i32]);
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = sgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi(work[1_i32]));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = {
            let r_ = sroundup_lwork(lwkopt);
            r_
        };
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        sgeqp3(p, n, b, ldb, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    {
        slapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((b[(i, i)]).abs() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            slaset(None, p, p, zero, zero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                slacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            sorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            slaset(None, (p - l), n, zero, zero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            slaset(None, n, n, zero, one, q, ldq);
        }
        {
            slapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            sgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            sormr2(
                Side::Right,
                Trans::Transpose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                sormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, l, (n - l), zero, zero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        sgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((a[(i, i)]).abs() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        sorm2r(
            Side::Left,
            Trans::Transpose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            slaset(None, m, m, zero, zero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                slacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            sorg2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            slapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            slaset(None, (m - k), (n - l), zero, zero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            sgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                sormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, k, ((n - l) - k), zero, zero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            sgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                sorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwkopt);
        r_
    };
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sggsvp3`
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
pub fn sggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    mut u: &mut Fa<f32>,
    ldu: i32,
    mut v: &mut Fa<f32>,
    ldv: i32,
    mut q: &mut Fa<f32>,
    ldq: i32,
    mut iwork: &mut Fa<i32>,
    mut tau: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = sgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi(work[1_i32]);
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = sgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi(work[1_i32]));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = {
            let r_ = sroundup_lwork(lwkopt);
            r_
        };
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l));
        }
    }
    if lquery {
        {
            return Ok((k, l));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        sgeqp3(p, n, b, ldb, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    {
        slapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((b[(i, i)]).abs() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            slaset(None, p, p, zero, zero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                slacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            sorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            slaset(None, (p - l), n, zero, zero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            slaset(None, n, n, zero, one, q, ldq);
        }
        {
            slapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            sgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            sormr2(
                Side::Right,
                Trans::Transpose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                sormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, l, (n - l), zero, zero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        sgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((a[(i, i)]).abs() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        sorm2r(
            Side::Left,
            Trans::Transpose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            slaset(None, m, m, zero, zero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                slacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            sorg2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            slapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            slaset(None, (m - k), (n - l), zero, zero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            sgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                sormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, k, ((n - l) - k), zero, zero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            sgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                sorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwkopt);
        r_
    };
    {
        return Ok((k, l));
    }

    Ok((k, l))
}

/// Real Double Precision implementation of `dggsvp3`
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
pub fn dggsvp3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    lda: i32,
    ldb: i32,
    tola: f64,
    tolb: f64,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut tau_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = dgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi(work[1_i32]);
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = dgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi(work[1_i32]));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = fr(lwkopt);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        dgeqp3(p, n, b, ldb, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    {
        dlapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((b[(i, i)]).abs() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            dlaset(None, p, p, zero, zero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                dlacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            dorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            dlaset(None, (p - l), n, zero, zero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            dlaset(None, n, n, zero, one, q, ldq);
        }
        {
            dlapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            dgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            dormr2(
                Side::Right,
                Trans::Transpose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, l, (n - l), zero, zero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        dgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((a[(i, i)]).abs() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        dorm2r(
            Side::Left,
            Trans::Transpose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            dlaset(None, m, m, zero, zero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                dlacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            dorg2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            dlapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            dlaset(None, (m - k), (n - l), zero, zero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            dgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, k, ((n - l) - k), zero, zero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            dgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                dorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = fr(lwkopt);
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dggsvp3`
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
pub fn dggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    mut u: &mut Fa<f64>,
    ldu: i32,
    mut v: &mut Fa<f64>,
    ldv: i32,
    mut q: &mut Fa<f64>,
    ldq: i32,
    mut iwork: &mut Fa<i32>,
    mut tau: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = dgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi(work[1_i32]);
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = dgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi(work[1_i32]));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = fr(lwkopt);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l));
        }
    }
    if lquery {
        {
            return Ok((k, l));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        dgeqp3(p, n, b, ldb, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    {
        dlapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((b[(i, i)]).abs() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            dlaset(None, p, p, zero, zero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                dlacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            dorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            dlaset(None, (p - l), n, zero, zero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            dlaset(None, n, n, zero, one, q, ldq);
        }
        {
            dlapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            dgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            dormr2(
                Side::Right,
                Trans::Transpose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, l, (n - l), zero, zero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        dgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((a[(i, i)]).abs() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        dorm2r(
            Side::Left,
            Trans::Transpose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            dlaset(None, m, m, zero, zero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                dlacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            dorg2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            dlapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = zero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            dlaset(None, (m - k), (n - l), zero, zero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            dgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, k, ((n - l) - k), zero, zero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            dgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                dorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = fr(lwkopt);
    {
        return Ok((k, l));
    }

    Ok((k, l))
}

/// Complex Single Precision implementation of `cggsvp3`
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
pub fn cggsvp3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    lda: i32,
    ldb: i32,
    tola: f32,
    tolb: f32,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut tau_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = cgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi((work[1_i32]).real_part());
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = cgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi((work[1_i32]).real_part()));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        cgeqp3(p, n, b, ldb, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    {
        clapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (b[(i, i)].modulus() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            claset(None, p, p, czero, czero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                clacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            cung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            claset(None, (p - l), n, czero, czero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            claset(None, n, n, czero, cone, q, ldq);
        }
        {
            clapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            cgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            cunmr2(
                Side::Right,
                Trans::ConjugateTranspose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                cunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, l, (n - l), czero, czero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n - l))));
        let w4_o = w4_.clone();
        cgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(
            rwork,
            0,
            i32::min(w4_n, i32::max(1, 2 * (n - l))),
            &w4_,
            &w4_o,
        );
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)].modulus() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        cunm2r(
            Side::Left,
            Trans::ConjugateTranspose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            claset(None, m, m, czero, czero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                clacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            cung2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            clapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            claset(None, (m - k), (n - l), czero, czero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            cgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                cunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, k, ((n - l) - k), czero, czero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            cgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                cunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cggsvp3`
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
pub fn cggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    mut u: &mut Fa<Complex<f32>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f32>>,
    ldv: i32,
    mut q: &mut Fa<Complex<f32>>,
    ldq: i32,
    mut iwork: &mut Fa<i32>,
    mut rwork: &mut Fa<f32>,
    mut tau: &mut Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = cgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi((work[1_i32]).real_part());
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = cgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi((work[1_i32]).real_part()));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l));
        }
    }
    if lquery {
        {
            return Ok((k, l));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        cgeqp3(p, n, b, ldb, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    {
        clapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (b[(i, i)].modulus() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            claset(None, p, p, czero, czero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                clacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            cung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            claset(None, (p - l), n, czero, czero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            claset(None, n, n, czero, cone, q, ldq);
        }
        {
            clapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            cgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            cunmr2(
                Side::Right,
                Trans::ConjugateTranspose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                cunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, l, (n - l), czero, czero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n - l))));
        let w4_o = w4_.clone();
        cgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(
            rwork,
            0,
            i32::min(w4_n, i32::max(1, 2 * (n - l))),
            &w4_,
            &w4_o,
        );
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)].modulus() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        cunm2r(
            Side::Left,
            Trans::ConjugateTranspose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            claset(None, m, m, czero, czero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                clacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            cung2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            clapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            claset(None, (m - k), (n - l), czero, czero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            cgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                cunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, k, ((n - l) - k), czero, czero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            cgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                cunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok((k, l));
    }

    Ok((k, l))
}

/// Complex Double Precision implementation of `zggsvp3`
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
pub fn zggsvp3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    lda: i32,
    ldb: i32,
    tola: f64,
    tolb: f64,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut tau_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = zgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi((work[1_i32]).real_part());
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = zgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi((work[1_i32]).real_part()));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        zgeqp3(p, n, b, ldb, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    {
        zlapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (b[(i, i)].modulus() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            zlaset(None, p, p, czero, czero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                zlacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            zung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            zlaset(None, (p - l), n, czero, czero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            zlaset(None, n, n, czero, cone, q, ldq);
        }
        {
            zlapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            zgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            zunmr2(
                Side::Right,
                Trans::ConjugateTranspose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                zunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, l, (n - l), czero, czero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n - l))));
        let w4_o = w4_.clone();
        zgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(
            rwork,
            0,
            i32::min(w4_n, i32::max(1, 2 * (n - l))),
            &w4_,
            &w4_o,
        );
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)].modulus() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        zunm2r(
            Side::Left,
            Trans::ConjugateTranspose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            zlaset(None, m, m, czero, czero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                zlacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            zung2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            zlapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            zlaset(None, (m - k), (n - l), czero, czero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            zgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                zunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, k, ((n - l) - k), czero, czero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            zgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                zunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zggsvp3`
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
pub fn zggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    mut u: &mut Fa<Complex<f64>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f64>>,
    ldv: i32,
    mut q: &mut Fa<Complex<f64>>,
    ldq: i32,
    mut iwork: &mut Fa<i32>,
    mut rwork: &mut Fa<f64>,
    mut tau: &mut Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut forwrd: bool = false;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    forwrd = true;
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (p < 0) {
        info = -(5);
    } else if (n < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(8);
    } else if (ldb < imax(1, p)) {
        info = -(10);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(24);
    }
    if (info == 0) {
        {
            let q_ = zgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = toi((work[1_i32]).real_part());
        if wantv {
            lwkopt = imax(lwkopt, p);
        }
        lwkopt = imax(lwkopt, imin(n, p));
        lwkopt = imax(lwkopt, m);
        if wantq {
            lwkopt = imax(lwkopt, n);
        }
        {
            let q_ = zgeqp3_work_size(m, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = imax(lwkopt, toi((work[1_i32]).real_part()));
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l));
        }
    }
    if lquery {
        {
            return Ok((k, l));
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        zgeqp3(p, n, b, ldb, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    {
        zlapmt(forwrd, m, n, a, lda, iwork);
    }
    l = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(p, n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (b[(i, i)].modulus() > tolb) {
                l = (l + 1);
            }

            i += st_;
        }
    }
    if wantv {
        {
            zlaset(None, p, p, czero, czero, v, ldv);
        }
        if (p > 1) {
            {
                let w2_ld = (ldb).max(1);
                let w2_ = mwin(
                    b,
                    (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                );
                let w4_o = w4_.clone();
                zlacpy(Some(Uplo::Lower), (p - 1), n, &w2_, ldb, &mut w4_, ldv);
                mput_(
                    v,
                    (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (p))));
            let w2_o = w2_.clone();
            zung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (p))), &w2_, &w2_o);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (l - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), l, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    b[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (p > l) {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
            );
            let w2_o = w2_.clone();
            zlaset(None, (p - l), n, czero, czero, &mut w2_, ldb);
            mput_(
                b,
                ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    if wantq {
        {
            zlaset(None, n, n, czero, cone, q, ldq);
        }
        {
            zlapmt(forwrd, n, n, q, ldq, iwork);
        }
    }
    if ((p >= l) && (n != l)) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (l))));
            let w2_o = w2_.clone();
            zgerq2(l, n, b, ldb, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (l))), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            zunmr2(
                Side::Right,
                Trans::ConjugateTranspose,
                m,
                n,
                l,
                b,
                ldb,
                tau,
                a,
                lda,
                &mut w2_,
            )?;
            info = 0;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                zunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    n,
                    l,
                    b,
                    ldb,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, l, (n - l), czero, czero, b, ldb);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((((j - n) + l) + 1), l, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        let w2_n = (lwork).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n - l))));
        let w4_o = w4_.clone();
        zgeqp3(m, (n - l), a, lda, iwork, tau, &mut w2_, &mut w4_)?;
        info = 0;
        vput_(work, 0, w2_n, &w2_, &w2_o);
        vput_(
            rwork,
            0,
            i32::min(w4_n, i32::max(1, 2 * (n - l))),
            &w4_,
            &w4_o,
        );
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, (n - l)), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)].modulus() > tola) {
                k = (k + 1);
            }

            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (lda).max(1),
            (((a.len() as i32 - (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                + (lda).max(1)
                - 1)
                / (lda).max(1))
            .max(1),
        );
        let mut w2_ = mwin(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        zunm2r(
            Side::Left,
            Trans::ConjugateTranspose,
            m,
            l,
            imin(m, (n - l)),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        info = 0;
        mput_(
            a,
            (1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(w2_c, i32::max(1, (l))),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            zlaset(None, m, m, czero, czero, u, ldu);
        }
        if (m > 1) {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (n - l)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                );
                let w4_o = w4_.clone();
                zlacpy(
                    Some(Uplo::Lower),
                    (m - 1),
                    (n - l),
                    &w2_,
                    lda,
                    &mut w4_,
                    ldu,
                );
                mput_(
                    u,
                    (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (n - l))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (m))));
            let w2_o = w2_.clone();
            zung2r(m, m, imin(m, (n - l)), u, ldu, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (m))), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            zlapmt(forwrd, n, (n - l), q, ldq, iwork);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (k - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
            );
            let w2_o = w2_.clone();
            zlaset(None, (m - k), (n - l), czero, czero, &mut w2_, lda);
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - l))),
                &w2_,
                &w2_o,
            );
        }
    }
    if ((n - l) > k) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (k))));
            let w2_o = w2_.clone();
            zgerq2(k, (n - l), a, lda, tau, &mut w2_)?;
            info = 0;
            vput_(work, 0, i32::min(w2_n, i32::max(1, (k))), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                zunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    (n - l),
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                info = 0;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, k, ((n - l) - k), czero, czero, a, lda);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((((n - l) - k) + 1), (n - l), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + l) + k) + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    if (m > k) {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32
                    - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, (l))));
            let w4_o = w4_.clone();
            zgeqr2((m - k), l, &mut w2_, lda, tau, &mut w4_)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (l))),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, (l))), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (imin((m - k), l))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                zunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    (m - k),
                    imin((m - k), l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = 0;
                mput_(
                    u,
                    (1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m - k))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, 0, w6_n, &w6_, &w6_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (((n - l) + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (((((j - n) + k) + l) + 1), m, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        a[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok((k, l));
    }

    Ok((k, l))
}

/// Real Single Precision implementation of `sggsvd3`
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
pub fn sggsvd3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    lda: i32,
    ldb: i32,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f32 = zero;
    let mut bnorm: f32 = zero;
    let mut smax: f32 = zero;
    let mut temp: f32 = zero;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = sggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi(work[1_i32]));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = {
            let r_ = sroundup_lwork(lwkopt);
            r_
        };
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = slamch(MachineParam::Precision);
    unfl = slamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
        let w4_o = w4_.clone();
        let t_ = sggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = stgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, work, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                work[(k + isub)] = work[(k + i)];
                work[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwkopt);
        r_
    };
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sggsvd3`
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
pub fn sggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut alpha: &mut Fa<f32>,
    mut beta: &mut Fa<f32>,
    mut u: &mut Fa<f32>,
    ldu: i32,
    mut v: &mut Fa<f32>,
    ldv: i32,
    mut q: &mut Fa<f32>,
    ldq: i32,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f32 = zero;
    let mut bnorm: f32 = zero;
    let mut smax: f32 = zero;
    let mut temp: f32 = zero;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = sggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi(work[1_i32]));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = {
            let r_ = sroundup_lwork(lwkopt);
            r_
        };
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l, info));
        }
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = slamch(MachineParam::Precision);
    unfl = slamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
        let w4_o = w4_.clone();
        let t_ = sggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = stgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, work, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                work[(k + isub)] = work[(k + i)];
                work[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwkopt);
        r_
    };
    {
        return Ok((k, l, info));
    }

    Ok((k, l, info))
}

/// Real Double Precision implementation of `dggsvd3`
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
pub fn dggsvd3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    lda: i32,
    ldb: i32,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f64 = zero;
    let mut bnorm: f64 = zero;
    let mut smax: f64 = zero;
    let mut temp: f64 = zero;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = dggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi(work[1_i32]));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = fr(lwkopt);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = dlamch(MachineParam::Precision);
    unfl = dlamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
        let w4_o = w4_.clone();
        let t_ = dggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = dtgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, work, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                work[(k + isub)] = work[(k + i)];
                work[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = fr(lwkopt);
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dggsvd3`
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
pub fn dggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut alpha: &mut Fa<f64>,
    mut beta: &mut Fa<f64>,
    mut u: &mut Fa<f64>,
    ldu: i32,
    mut v: &mut Fa<f64>,
    ldv: i32,
    mut q: &mut Fa<f64>,
    ldq: i32,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f64 = zero;
    let mut bnorm: f64 = zero;
    let mut smax: f64 = zero;
    let mut temp: f64 = zero;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = dggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi(work[1_i32]));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = fr(lwkopt);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l, info));
        }
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = dlamch(MachineParam::Precision);
    unfl = dlamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
        let w4_o = w4_.clone();
        let t_ = dggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = dtgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, work, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                work[(k + isub)] = work[(k + i)];
                work[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = fr(lwkopt);
    {
        return Ok((k, l, info));
    }

    Ok((k, l, info))
}

/// Complex Single Precision implementation of `cggsvd3`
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
pub fn cggsvd3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    lda: i32,
    ldb: i32,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f32 = zero;
    let mut bnorm: f32 = zero;
    let mut smax: f32 = zero;
    let mut temp: f32 = zero;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = cggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi((work[1_i32]).real_part()));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = slamch(MachineParam::Precision);
    unfl = slamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, ((n + 1) - 1), w6_n);
        let w6_o = w6_.clone();
        let t_ = cggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, ((n + 1) - 1), w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = ctgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, rwork, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                rwork[(k + isub)] = rwork[(k + i)];
                rwork[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cggsvd3`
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
pub fn cggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut alpha: &mut Fa<f32>,
    mut beta: &mut Fa<f32>,
    mut u: &mut Fa<Complex<f32>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f32>>,
    ldv: i32,
    mut q: &mut Fa<Complex<f32>>,
    ldq: i32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f32 = zero;
    let mut bnorm: f32 = zero;
    let mut smax: f32 = zero;
    let mut temp: f32 = zero;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = cggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi((work[1_i32]).real_part()));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l, info));
        }
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = slamch(MachineParam::Precision);
    unfl = slamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, ((n + 1) - 1), w6_n);
        let w6_o = w6_.clone();
        let t_ = cggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, ((n + 1) - 1), w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = ctgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, rwork, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                rwork[(k + isub)] = rwork[(k + i)];
                rwork[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok((k, l, info));
    }

    Ok((k, l, info))
}

/// Complex Double Precision implementation of `zggsvd3`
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
pub fn zggsvd3_work_size(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    lda: i32,
    ldb: i32,
    ldu: i32,
    ldv: i32,
    ldq: i32,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f64 = zero;
    let mut bnorm: f64 = zero;
    let mut smax: f64 = zero;
    let mut temp: f64 = zero;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    lwork = -1;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = zggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi((work[1_i32]).real_part()));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = dlamch(MachineParam::Precision);
    unfl = dlamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, ((n + 1) - 1), w6_n);
        let w6_o = w6_.clone();
        let t_ = zggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, ((n + 1) - 1), w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = ztgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, rwork, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                rwork[(k + isub)] = rwork[(k + i)];
                rwork[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zggsvd3`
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
pub fn zggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut alpha: &mut Fa<f64>,
    mut beta: &mut Fa<f64>,
    mut u: &mut Fa<Complex<f64>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f64>>,
    ldv: i32,
    mut q: &mut Fa<Complex<f64>>,
    ldq: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut l: i32 = 0;
    let mut lwork: i32 = 0;
    let mut wantq: bool = false;
    let mut wantu: bool = false;
    let mut wantv: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut ibnd: i32 = 0;
    let mut isub: i32 = 0;
    let mut j: i32 = 0;
    let mut ncycle: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut anorm: f64 = zero;
    let mut bnorm: f64 = zero;
    let mut smax: f64 = zero;
    let mut temp: f64 = zero;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    lwork = work.len() as i32;
    wantu = (jobu == GsvdVec::Compute);
    wantv = (jobv == GsvdVec::Compute);
    wantq = (jobq == GsvdVec::Compute);
    lquery = (lwork == -(1));
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (p < 0) {
        info = -(6);
    } else if (lda < imax(1, m)) {
        info = -(10);
    } else if (ldb < imax(1, p)) {
        info = -(12);
    } else if ((ldu < 1) || (wantu && (ldu < m))) {
        info = -(16);
    } else if ((ldv < 1) || (wantv && (ldv < p))) {
        info = -(18);
    } else if ((ldq < 1) || (wantq && (ldq < n))) {
        info = -(20);
    } else if ((lwork < 1) && !(lquery)) {
        info = -(22);
    }
    if (info == 0) {
        {
            let q_ = zggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = (n + toi((work[1_i32]).real_part()));
        lwkopt = imax((2 * n), lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, l, info));
        }
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::One, m, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    bnorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((p), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::One, p, n, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((p), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ulp = dlamch(MachineParam::Precision);
    unfl = dlamch(MachineParam::SafeMin);
    tola = ((fr(imax(m, n)) * fmax(anorm, unfl)) * ulp);
    tolb = ((fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp);
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, ((n + 1) - 1), w6_n);
        let w6_o = w6_.clone();
        let t_ = zggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, ((n + 1) - 1), w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = ztgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        ncycle = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, rwork, 1);
    }
    ibnd = imin(l, (m - k));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[(k + i)];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[(k + j)];
                    if (temp > smax) {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if (isub != i) {
                rwork[(k + isub)] = rwork[(k + i)];
                rwork[(k + i)] = smax;
                iwork[(k + i)] = (k + isub);
            } else {
                iwork[(k + i)] = (k + i);
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok((k, l, info));
    }

    Ok((k, l, info))
}
