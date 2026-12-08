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

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::identity_op,
    clippy::if_not_else
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::rot::rot_cells;
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::geqp3::{
    cgeqp3, cgeqp3_work_size, dgeqp3, dgeqp3_work_size, sgeqp3, sgeqp3_work_size, zgeqp3,
    zgeqp3_work_size,
};
use crate::geqr2::{cgeqr2, dgeqr2, sgeqr2, zgeqr2};
use crate::gerq2::{cgerq2, dgerq2, sgerq2, zgerq2};
use crate::helpers::win::{mput_, mwin, rview, vput_, vwin, wview};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lapmt::{clapmt, dlapmt, slapmt, zlapmt};
use crate::lartg::{dlartg, slartg};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::lasmall::{clags2, clapll, dlags2, dlapll, slags2, slapll, zlags2, zlapll};
use crate::options::{GsvdVec, Norm, Side, Trans, Uplo};
use crate::org2r::{cung2r, dorg2r, sorg2r, zung2r};
use crate::orm2r::{cunm2r, dorm2r, sorm2r, zunm2r};
use crate::ormrq::{cunmr2, dormr2, sormr2, zunmr2};
use crate::roundup_lwork::{droundup_lwork, sroundup_lwork};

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

const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

/// Fortran `INT(x)` of a real.
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

/// Real Single Precision implementation of `stgsja`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn stgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    a: &mut Fa<f32>,
    lda: i32,
    b: &mut Fa<f32>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    alpha: &mut Fa<f32>,
    beta: &mut Fa<f32>,
    u: &mut Fa<f32>,
    ldu: i32,
    v: &mut Fa<f32>,
    ldv: i32,
    q: &mut Fa<f32>,
    ldq: i32,
    work: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let mut info: i32;

    let mut upper: bool;

    let mut i: i32;
    let mut j: i32;
    let mut kcycle: i32;
    let mut a1: f32;
    let mut a2: f32;
    let mut a3: f32;
    let mut b1: f32;
    let mut b2: f32;
    let mut b3: f32;
    let mut csq: f32;
    let mut csu: f32;
    let mut csv: f32;
    let mut error: f32;
    let mut gamma: f32;
    let mut rwk: f32 = zero;
    let mut snq: f32;
    let mut snu: f32;
    let mut snv: f32;
    let mut ssmin: f32 = zero;
    let hugenum: f32 = slamch(MachineParam::OverflowThreshold);
    let initu: bool = jobu == GsvdVec::Identity;
    let wantu: bool = initu || (jobu == GsvdVec::Compute);
    let initv: bool = jobv == GsvdVec::Identity;
    let wantv: bool = initv || (jobv == GsvdVec::Compute);
    let initq: bool = jobq == GsvdVec::Identity;
    let wantq: bool = initq || (jobq == GsvdVec::Compute);
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(18);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(20);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(22);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
                                    if (k + i) <= m {
                                        a1 = a[((k + i), ((n - l) + i))];
                                    }
                                    if (k + j) <= m {
                                        a3 = a[((k + j), ((n - l) + j))];
                                    }
                                    b1 = b[(i, ((n - l) + i))];
                                    b3 = b[(j, ((n - l) + j))];
                                    if upper {
                                        if (k + i) <= m {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if (k + j) <= m {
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
                                    if (k + j) <= m {
                                        {
                                            let (xo_, yo_) = (
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                l,
                                                std::cell::Cell::from_mut(a.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, i32::abs(lda)),
                                                (yo_, i32::abs(lda)),
                                                csu,
                                                snu,
                                            );
                                        }
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, i32::abs(ldb)),
                                            (yo_, i32::abs(ldb)),
                                            csv,
                                            snv,
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            imin(k + l, m),
                                            std::cell::Cell::from_mut(a.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    if upper {
                                        if (k + i) <= m {
                                            a[((k + i), ((n - l) + j))] = zero;
                                        }
                                        b[(i, ((n - l) + j))] = zero;
                                    } else {
                                        if (k + j) <= m {
                                            a[((k + j), ((n - l) + i))] = zero;
                                        }
                                        b[(j, ((n - l) + i))] = zero;
                                    }
                                    if wantu && ((k + j) <= m) {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                m,
                                                std::cell::Cell::from_mut(u.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csu,
                                                snu,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                p,
                                                std::cell::Cell::from_mut(v.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csv,
                                                snv,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                n,
                                                std::cell::Cell::from_mut(q.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csq,
                                                snq,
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
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let ow2_ = (k + i) - 1
                                        + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                                    scopy((l - i) + 1, &rview(a.get_data(), ow2_), lda, work, 1);
                                }
                                {
                                    let ow2_ =
                                        i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                                    let ow4_ = (l + 1) - 1;

                                    scopy(
                                        (l - i) + 1,
                                        &rview(b.get_data(), ow2_),
                                        ldb,
                                        &mut wview(work.get_data_mut(), ow4_),
                                        1,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    slapll((l - i) + 1, work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if (error).abs() <= fmin(tola, tolb) {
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
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = a[((k + i), ((n - l) + i))];
                b1 = b[(i, ((n - l) + i))];
                gamma = b1 / a1;
                if (gamma <= hugenum) && (gamma >= -(hugenum)) {
                    if gamma < zero {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            sscal((l - i) + 1, -(one), &mut wview(b.get_data_mut(), ow2_), ldb);
                        }
                        if wantv {
                            {
                                let ow2_ = 1 - 1 + (i - 1) * (v.get_shape()[0] as i32);

                                sscal(p, -(one), &mut wview(v.get_data_mut(), ow2_), 1);
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[k + i];
                        let mut t2_ = alpha[k + i];
                        slartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[k + i] = t1_;
                        alpha[k + i] = t2_;
                    }
                    if alpha[k + i] >= beta[k + i] {
                        {
                            let ow2_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            sscal(
                                (l - i) + 1,
                                one / alpha[k + i],
                                &mut wview(a.get_data_mut(), ow2_),
                                lda,
                            );
                        }
                    } else {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            sscal(
                                (l - i) + 1,
                                one / beta[k + i],
                                &mut wview(b.get_data_mut(), ow2_),
                                ldb,
                            );
                        }
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                            let ow4_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            scopy(
                                (l - i) + 1,
                                &rview(b.get_data(), ow2_),
                                ldb,
                                &mut wview(a.get_data_mut(), ow4_),
                                lda,
                            );
                        }
                    }
                } else {
                    alpha[k + i] = zero;
                    beta[k + i] = one;
                    {
                        let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                        let ow4_ = (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                        scopy(
                            (l - i) + 1,
                            &rview(b.get_data(), ow2_),
                            ldb,
                            &mut wview(a.get_data_mut(), ow4_),
                            lda,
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
        if (k + l) < n {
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

    let ncycle: i32 = kcycle;
    Ok((ncycle, info))
}

/// Real Double Precision implementation of `dtgsja`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dtgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    a: &mut Fa<f64>,
    lda: i32,
    b: &mut Fa<f64>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    alpha: &mut Fa<f64>,
    beta: &mut Fa<f64>,
    u: &mut Fa<f64>,
    ldu: i32,
    v: &mut Fa<f64>,
    ldv: i32,
    q: &mut Fa<f64>,
    ldq: i32,
    work: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let mut info: i32;

    let mut upper: bool;

    let mut i: i32;
    let mut j: i32;
    let mut kcycle: i32;
    let mut a1: f64;
    let mut a2: f64;
    let mut a3: f64;
    let mut b1: f64;
    let mut b2: f64;
    let mut b3: f64;
    let mut csq: f64;
    let mut csu: f64;
    let mut csv: f64;
    let mut error: f64;
    let mut gamma: f64;
    let mut rwk: f64 = zero;
    let mut snq: f64;
    let mut snu: f64;
    let mut snv: f64;
    let mut ssmin: f64 = zero;
    let hugenum: f64 = dlamch(MachineParam::OverflowThreshold);
    let initu: bool = jobu == GsvdVec::Identity;
    let wantu: bool = initu || (jobu == GsvdVec::Compute);
    let initv: bool = jobv == GsvdVec::Identity;
    let wantv: bool = initv || (jobv == GsvdVec::Compute);
    let initq: bool = jobq == GsvdVec::Identity;
    let wantq: bool = initq || (jobq == GsvdVec::Compute);
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(18);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(20);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(22);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
                                    if (k + i) <= m {
                                        a1 = a[((k + i), ((n - l) + i))];
                                    }
                                    if (k + j) <= m {
                                        a3 = a[((k + j), ((n - l) + j))];
                                    }
                                    b1 = b[(i, ((n - l) + i))];
                                    b3 = b[(j, ((n - l) + j))];
                                    if upper {
                                        if (k + i) <= m {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if (k + j) <= m {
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
                                    if (k + j) <= m {
                                        {
                                            let (xo_, yo_) = (
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                l,
                                                std::cell::Cell::from_mut(a.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, i32::abs(lda)),
                                                (yo_, i32::abs(lda)),
                                                csu,
                                                snu,
                                            );
                                        }
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, i32::abs(ldb)),
                                            (yo_, i32::abs(ldb)),
                                            csv,
                                            snv,
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            imin(k + l, m),
                                            std::cell::Cell::from_mut(a.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    if upper {
                                        if (k + i) <= m {
                                            a[((k + i), ((n - l) + j))] = zero;
                                        }
                                        b[(i, ((n - l) + j))] = zero;
                                    } else {
                                        if (k + j) <= m {
                                            a[((k + j), ((n - l) + i))] = zero;
                                        }
                                        b[(j, ((n - l) + i))] = zero;
                                    }
                                    if wantu && ((k + j) <= m) {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                m,
                                                std::cell::Cell::from_mut(u.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csu,
                                                snu,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                p,
                                                std::cell::Cell::from_mut(v.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csv,
                                                snv,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                n,
                                                std::cell::Cell::from_mut(q.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csq,
                                                snq,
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
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let ow2_ = (k + i) - 1
                                        + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                                    dcopy((l - i) + 1, &rview(a.get_data(), ow2_), lda, work, 1);
                                }
                                {
                                    let ow2_ =
                                        i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                                    let ow4_ = (l + 1) - 1;

                                    dcopy(
                                        (l - i) + 1,
                                        &rview(b.get_data(), ow2_),
                                        ldb,
                                        &mut wview(work.get_data_mut(), ow4_),
                                        1,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    dlapll((l - i) + 1, work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if (error).abs() <= fmin(tola, tolb) {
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
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = a[((k + i), ((n - l) + i))];
                b1 = b[(i, ((n - l) + i))];
                gamma = b1 / a1;
                if (gamma <= hugenum) && (gamma >= -(hugenum)) {
                    if gamma < zero {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            dscal((l - i) + 1, -(one), &mut wview(b.get_data_mut(), ow2_), ldb);
                        }
                        if wantv {
                            {
                                let ow2_ = 1 - 1 + (i - 1) * (v.get_shape()[0] as i32);

                                dscal(p, -(one), &mut wview(v.get_data_mut(), ow2_), 1);
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[k + i];
                        let mut t2_ = alpha[k + i];
                        dlartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[k + i] = t1_;
                        alpha[k + i] = t2_;
                    }
                    if alpha[k + i] >= beta[k + i] {
                        {
                            let ow2_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            dscal(
                                (l - i) + 1,
                                one / alpha[k + i],
                                &mut wview(a.get_data_mut(), ow2_),
                                lda,
                            );
                        }
                    } else {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            dscal(
                                (l - i) + 1,
                                one / beta[k + i],
                                &mut wview(b.get_data_mut(), ow2_),
                                ldb,
                            );
                        }
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                            let ow4_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            dcopy(
                                (l - i) + 1,
                                &rview(b.get_data(), ow2_),
                                ldb,
                                &mut wview(a.get_data_mut(), ow4_),
                                lda,
                            );
                        }
                    }
                } else {
                    alpha[k + i] = zero;
                    beta[k + i] = one;
                    {
                        let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                        let ow4_ = (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                        dcopy(
                            (l - i) + 1,
                            &rview(b.get_data(), ow2_),
                            ldb,
                            &mut wview(a.get_data_mut(), ow4_),
                            lda,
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
        if (k + l) < n {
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

    let ncycle: i32 = kcycle;
    Ok((ncycle, info))
}

/// Complex Single Precision implementation of `ctgsja`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn ctgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    a: &mut Fa<Complex<f32>>,
    lda: i32,
    b: &mut Fa<Complex<f32>>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    alpha: &mut Fa<f32>,
    beta: &mut Fa<f32>,
    u: &mut Fa<Complex<f32>>,
    ldu: i32,
    v: &mut Fa<Complex<f32>>,
    ldv: i32,
    q: &mut Fa<Complex<f32>>,
    ldq: i32,
    work: &mut Fa<Complex<f32>>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let mut info: i32;

    let mut upper: bool;

    let mut i: i32;
    let mut j: i32;
    let mut kcycle: i32;
    let mut a1: f32;
    let mut a3: f32;
    let mut b1: f32;
    let mut b3: f32;
    let mut csq: f32;
    let mut csu: f32;
    let mut csv: f32;
    let mut error: f32;
    let mut gamma: f32;
    let mut rwk: f32 = zero;
    let mut ssmin: f32 = zero;
    let mut a2: Complex<f32>;
    let mut b2: Complex<f32>;
    let mut snq: Complex<f32>;
    let mut snu: Complex<f32>;
    let mut snv: Complex<f32>;
    let hugenum: f32 = slamch(MachineParam::OverflowThreshold);
    let initu: bool = jobu == GsvdVec::Identity;
    let wantu: bool = initu || (jobu == GsvdVec::Compute);
    let initv: bool = jobv == GsvdVec::Identity;
    let wantv: bool = initv || (jobv == GsvdVec::Compute);
    let initq: bool = jobq == GsvdVec::Identity;
    let wantq: bool = initq || (jobq == GsvdVec::Compute);
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(18);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(20);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(22);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
                                    if (k + i) <= m {
                                        a1 = (a[((k + i), ((n - l) + i))]).real_part();
                                    }
                                    if (k + j) <= m {
                                        a3 = (a[((k + j), ((n - l) + j))]).real_part();
                                    }
                                    b1 = (b[(i, ((n - l) + i))]).real_part();
                                    b3 = (b[(j, ((n - l) + j))]).real_part();
                                    if upper {
                                        if (k + i) <= m {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if (k + j) <= m {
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
                                    if (k + j) <= m {
                                        {
                                            let (xo_, yo_) = (
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                l,
                                                std::cell::Cell::from_mut(a.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, i32::abs(lda)),
                                                (yo_, i32::abs(lda)),
                                                csu,
                                                (snu).conjugate(),
                                            );
                                        }
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, i32::abs(ldb)),
                                            (yo_, i32::abs(ldb)),
                                            csv,
                                            (snv).conjugate(),
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            imin(k + l, m),
                                            std::cell::Cell::from_mut(a.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    if upper {
                                        if (k + i) <= m {
                                            a[((k + i), ((n - l) + j))] = czero;
                                        }
                                        b[(i, ((n - l) + j))] = czero;
                                    } else {
                                        if (k + j) <= m {
                                            a[((k + j), ((n - l) + i))] = czero;
                                        }
                                        b[(j, ((n - l) + i))] = czero;
                                    }
                                    if (k + i) <= m {
                                        a[((k + i), ((n - l) + i))] =
                                            T::from_real((a[((k + i), ((n - l) + i))]).real_part());
                                    }
                                    if (k + j) <= m {
                                        a[((k + j), ((n - l) + j))] =
                                            T::from_real((a[((k + j), ((n - l) + j))]).real_part());
                                    }
                                    b[(i, ((n - l) + i))] =
                                        T::from_real((b[(i, ((n - l) + i))]).real_part());
                                    b[(j, ((n - l) + j))] =
                                        T::from_real((b[(j, ((n - l) + j))]).real_part());
                                    if wantu && ((k + j) <= m) {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                m,
                                                std::cell::Cell::from_mut(u.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csu,
                                                snu,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                p,
                                                std::cell::Cell::from_mut(v.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csv,
                                                snv,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                n,
                                                std::cell::Cell::from_mut(q.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csq,
                                                snq,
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
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let ow2_ = (k + i) - 1
                                        + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                                    ccopy((l - i) + 1, &rview(a.get_data(), ow2_), lda, work, 1);
                                }
                                {
                                    let ow2_ =
                                        i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                                    let ow4_ = (l + 1) - 1;

                                    ccopy(
                                        (l - i) + 1,
                                        &rview(b.get_data(), ow2_),
                                        ldb,
                                        &mut wview(work.get_data_mut(), ow4_),
                                        1,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    clapll((l - i) + 1, work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if (error).abs() <= fmin(tola, tolb) {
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
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = (a[((k + i), ((n - l) + i))]).real_part();
                b1 = (b[(i, ((n - l) + i))]).real_part();
                gamma = b1 / a1;
                if (gamma <= hugenum) && (gamma >= -(hugenum)) {
                    if gamma < zero {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            csscal((l - i) + 1, -(one), &mut wview(b.get_data_mut(), ow2_), ldb);
                        }
                        if wantv {
                            {
                                let ow2_ = 1 - 1 + (i - 1) * (v.get_shape()[0] as i32);

                                csscal(p, -(one), &mut wview(v.get_data_mut(), ow2_), 1);
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[k + i];
                        let mut t2_ = alpha[k + i];
                        slartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[k + i] = t1_;
                        alpha[k + i] = t2_;
                    }
                    if alpha[k + i] >= beta[k + i] {
                        {
                            let ow2_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            csscal(
                                (l - i) + 1,
                                one / alpha[k + i],
                                &mut wview(a.get_data_mut(), ow2_),
                                lda,
                            );
                        }
                    } else {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            csscal(
                                (l - i) + 1,
                                one / beta[k + i],
                                &mut wview(b.get_data_mut(), ow2_),
                                ldb,
                            );
                        }
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                            let ow4_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            ccopy(
                                (l - i) + 1,
                                &rview(b.get_data(), ow2_),
                                ldb,
                                &mut wview(a.get_data_mut(), ow4_),
                                lda,
                            );
                        }
                    }
                } else {
                    alpha[k + i] = zero;
                    beta[k + i] = one;
                    {
                        let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                        let ow4_ = (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                        ccopy(
                            (l - i) + 1,
                            &rview(b.get_data(), ow2_),
                            ldb,
                            &mut wview(a.get_data_mut(), ow4_),
                            lda,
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
        if (k + l) < n {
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

    let ncycle: i32 = kcycle;
    Ok((ncycle, info))
}

/// Complex Double Precision implementation of `ztgsja`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn ztgsja(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    k: i32,
    l: i32,
    a: &mut Fa<Complex<f64>>,
    lda: i32,
    b: &mut Fa<Complex<f64>>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    alpha: &mut Fa<f64>,
    beta: &mut Fa<f64>,
    u: &mut Fa<Complex<f64>>,
    ldu: i32,
    v: &mut Fa<Complex<f64>>,
    ldv: i32,
    q: &mut Fa<Complex<f64>>,
    ldq: i32,
    work: &mut Fa<Complex<f64>>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let mut info: i32;

    let mut upper: bool;

    let mut i: i32;
    let mut j: i32;
    let mut kcycle: i32;
    let mut a1: f64;
    let mut a3: f64;
    let mut b1: f64;
    let mut b3: f64;
    let mut csq: f64;
    let mut csu: f64;
    let mut csv: f64;
    let mut error: f64;
    let mut gamma: f64;
    let mut rwk: f64 = zero;
    let mut ssmin: f64 = zero;
    let mut a2: Complex<f64>;
    let mut b2: Complex<f64>;
    let mut snq: Complex<f64>;
    let mut snu: Complex<f64>;
    let mut snv: Complex<f64>;
    let hugenum: f64 = dlamch(MachineParam::OverflowThreshold);
    let initu: bool = jobu == GsvdVec::Identity;
    let wantu: bool = initu || (jobu == GsvdVec::Compute);
    let initv: bool = jobv == GsvdVec::Identity;
    let wantv: bool = initv || (jobv == GsvdVec::Compute);
    let initq: bool = jobq == GsvdVec::Identity;
    let wantq: bool = initq || (jobq == GsvdVec::Compute);
    info = 0;
    if !((initu || wantu) || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !((initv || wantv) || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !((initq || wantq) || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(18);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(20);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(22);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
                                    if (k + i) <= m {
                                        a1 = (a[((k + i), ((n - l) + i))]).real_part();
                                    }
                                    if (k + j) <= m {
                                        a3 = (a[((k + j), ((n - l) + j))]).real_part();
                                    }
                                    b1 = (b[(i, ((n - l) + i))]).real_part();
                                    b3 = (b[(j, ((n - l) + j))]).real_part();
                                    if upper {
                                        if (k + i) <= m {
                                            a2 = a[((k + i), ((n - l) + j))];
                                        }
                                        b2 = b[(i, ((n - l) + j))];
                                    } else {
                                        if (k + j) <= m {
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
                                    if (k + j) <= m {
                                        {
                                            let (xo_, yo_) = (
                                                ((k + j) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                                ((k + i) - 1
                                                    + (((n - l) + 1) - 1)
                                                        * (a.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                l,
                                                std::cell::Cell::from_mut(a.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, i32::abs(lda)),
                                                (yo_, i32::abs(lda)),
                                                csu,
                                                (snu).conjugate(),
                                            );
                                        }
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (j - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                            (i - 1
                                                + (((n - l) + 1) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, i32::abs(ldb)),
                                            (yo_, i32::abs(ldb)),
                                            csv,
                                            (snv).conjugate(),
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (a.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (a.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            imin(k + l, m),
                                            std::cell::Cell::from_mut(a.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    {
                                        let (xo_, yo_) = (
                                            (1 - 1
                                                + (((n - l) + j) - 1) * (b.get_shape()[0] as i32)),
                                            (1 - 1
                                                + (((n - l) + i) - 1) * (b.get_shape()[0] as i32)),
                                        );
                                        rot_cells(
                                            l,
                                            std::cell::Cell::from_mut(b.get_data_mut())
                                                .as_slice_of_cells(),
                                            (xo_, 1),
                                            (yo_, 1),
                                            csq,
                                            snq,
                                        );
                                    }
                                    if upper {
                                        if (k + i) <= m {
                                            a[((k + i), ((n - l) + j))] = czero;
                                        }
                                        b[(i, ((n - l) + j))] = czero;
                                    } else {
                                        if (k + j) <= m {
                                            a[((k + j), ((n - l) + i))] = czero;
                                        }
                                        b[(j, ((n - l) + i))] = czero;
                                    }
                                    if (k + i) <= m {
                                        a[((k + i), ((n - l) + i))] =
                                            T::from_real((a[((k + i), ((n - l) + i))]).real_part());
                                    }
                                    if (k + j) <= m {
                                        a[((k + j), ((n - l) + j))] =
                                            T::from_real((a[((k + j), ((n - l) + j))]).real_part());
                                    }
                                    b[(i, ((n - l) + i))] =
                                        T::from_real((b[(i, ((n - l) + i))]).real_part());
                                    b[(j, ((n - l) + j))] =
                                        T::from_real((b[(j, ((n - l) + j))]).real_part());
                                    if wantu && ((k + j) <= m) {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + ((k + j) - 1) * (u.get_shape()[0] as i32)),
                                                (1 - 1 + ((k + i) - 1) * (u.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                m,
                                                std::cell::Cell::from_mut(u.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csu,
                                                snu,
                                            );
                                        }
                                    }
                                    if wantv {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1 + (j - 1) * (v.get_shape()[0] as i32)),
                                                (1 - 1 + (i - 1) * (v.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                p,
                                                std::cell::Cell::from_mut(v.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csv,
                                                snv,
                                            );
                                        }
                                    }
                                    if wantq {
                                        {
                                            let (xo_, yo_) = (
                                                (1 - 1
                                                    + (((n - l) + j) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                                (1 - 1
                                                    + (((n - l) + i) - 1)
                                                        * (q.get_shape()[0] as i32)),
                                            );
                                            rot_cells(
                                                n,
                                                std::cell::Cell::from_mut(q.get_data_mut())
                                                    .as_slice_of_cells(),
                                                (xo_, 1),
                                                (yo_, 1),
                                                csq,
                                                snq,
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
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                {
                                    let ow2_ = (k + i) - 1
                                        + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                                    zcopy((l - i) + 1, &rview(a.get_data(), ow2_), lda, work, 1);
                                }
                                {
                                    let ow2_ =
                                        i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                                    let ow4_ = (l + 1) - 1;

                                    zcopy(
                                        (l - i) + 1,
                                        &rview(b.get_data(), ow2_),
                                        ldb,
                                        &mut wview(work.get_data_mut(), ow4_),
                                        1,
                                    );
                                }
                                {
                                    let w2_n = (1 + ((((l - i) + 1) - 1) * (1))).max(1);
                                    let mut w2_ = vwin(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                    );
                                    let w2_o = w2_.clone();
                                    zlapll((l - i) + 1, work, 1, &mut w2_, 1, &mut ssmin);
                                    vput_(
                                        work,
                                        (l + 1) - 1,
                                        i32::min(
                                            w2_n,
                                            i32::max(1, 1 + (((l - i) + 1) - 1) * i32::abs(1)),
                                        ),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                error = fmax(error, ssmin);

                                i += st_;
                            }
                        }
                        if (error).abs() <= fmin(tola, tolb) {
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
            let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(l, m - k), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                a1 = (a[((k + i), ((n - l) + i))]).real_part();
                b1 = (b[(i, ((n - l) + i))]).real_part();
                gamma = b1 / a1;
                if (gamma <= hugenum) && (gamma >= -(hugenum)) {
                    if gamma < zero {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            zdscal((l - i) + 1, -(one), &mut wview(b.get_data_mut(), ow2_), ldb);
                        }
                        if wantv {
                            {
                                let ow2_ = 1 - 1 + (i - 1) * (v.get_shape()[0] as i32);

                                zdscal(p, -(one), &mut wview(v.get_data_mut(), ow2_), 1);
                            }
                        }
                    }
                    {
                        let mut t1_ = beta[k + i];
                        let mut t2_ = alpha[k + i];
                        dlartg((gamma).abs(), one, &mut t1_, &mut t2_, &mut rwk);
                        beta[k + i] = t1_;
                        alpha[k + i] = t2_;
                    }
                    if alpha[k + i] >= beta[k + i] {
                        {
                            let ow2_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            zdscal(
                                (l - i) + 1,
                                one / alpha[k + i],
                                &mut wview(a.get_data_mut(), ow2_),
                                lda,
                            );
                        }
                    } else {
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);

                            zdscal(
                                (l - i) + 1,
                                one / beta[k + i],
                                &mut wview(b.get_data_mut(), ow2_),
                                ldb,
                            );
                        }
                        {
                            let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                            let ow4_ =
                                (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                            zcopy(
                                (l - i) + 1,
                                &rview(b.get_data(), ow2_),
                                ldb,
                                &mut wview(a.get_data_mut(), ow4_),
                                lda,
                            );
                        }
                    }
                } else {
                    alpha[k + i] = zero;
                    beta[k + i] = one;
                    {
                        let ow2_ = i - 1 + (((n - l) + i) - 1) * (b.get_shape()[0] as i32);
                        let ow4_ = (k + i) - 1 + (((n - l) + i) - 1) * (a.get_shape()[0] as i32);

                        zcopy(
                            (l - i) + 1,
                            &rview(b.get_data(), ow2_),
                            ldb,
                            &mut wview(a.get_data_mut(), ow4_),
                            lda,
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
        if (k + l) < n {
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

    let ncycle: i32 = kcycle;
    Ok((ncycle, info))
}

/// Real Single Precision implementation of `sggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (_czero, _cone) = (T::zero(), T::one());
    let mut a_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut tau_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32;
    let mut k: i32;
    let mut l: i32;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = sgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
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
        work[1_i32] = sroundup_lwork(lwkopt);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
            if (b[(i, i)]).abs() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            slaset(None, p, p, zero, zero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            sorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                slaset(
                    None,
                    p - l,
                    n,
                    zero,
                    zero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            sgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, l, n - l, zero, zero, b, ldb);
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
        sgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_)?;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)]).abs() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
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
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            slaset(None, m, m, zero, zero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            sorg2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            slapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                slaset(
                    None,
                    m - k,
                    n - l,
                    zero,
                    zero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            sgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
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
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, k, (n - l) - k, zero, zero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            sgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                sorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    work[1_i32] = sroundup_lwork(lwkopt);
    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn sggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    a: &mut Fa<f32>,
    lda: i32,
    b: &mut Fa<f32>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    u: &mut Fa<f32>,
    ldu: i32,
    v: &mut Fa<f32>,
    ldv: i32,
    q: &mut Fa<f32>,
    ldq: i32,
    iwork: &mut Fa<i32>,
    tau: &mut Fa<f32>,
    work: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = sgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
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
        work[1_i32] = sroundup_lwork(lwkopt);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        sgeqp3(p, n, b, ldb, iwork, tau, &mut w2_)?;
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
            if (b[(i, i)]).abs() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            slaset(None, p, p, zero, zero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            sorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                slaset(
                    None,
                    p - l,
                    n,
                    zero,
                    zero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            sgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, l, n - l, zero, zero, b, ldb);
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        sgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_)?;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)]).abs() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        sorm2r(
            Side::Left,
            Trans::Transpose,
            m,
            l,
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            slaset(None, m, m, zero, zero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            sorg2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            slapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                slaset(
                    None,
                    m - k,
                    n - l,
                    zero,
                    zero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            sgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                sormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            slaset(None, k, (n - l) - k, zero, zero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            sgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                sorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    work[1_i32] = sroundup_lwork(lwkopt);
    Ok((k, l))
}

/// Real Double Precision implementation of `dggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut tau_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32;
    let mut k: i32;
    let mut l: i32;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = dgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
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
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
            if (b[(i, i)]).abs() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            dlaset(None, p, p, zero, zero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            dorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                dlaset(
                    None,
                    p - l,
                    n,
                    zero,
                    zero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            dgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, l, n - l, zero, zero, b, ldb);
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
        dgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_)?;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)]).abs() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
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
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            dlaset(None, m, m, zero, zero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            dorg2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            dlapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                dlaset(
                    None,
                    m - k,
                    n - l,
                    zero,
                    zero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            dgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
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
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, k, (n - l) - k, zero, zero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            dgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                dorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    a: &mut Fa<f64>,
    lda: i32,
    b: &mut Fa<f64>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    u: &mut Fa<f64>,
    ldu: i32,
    v: &mut Fa<f64>,
    ldv: i32,
    q: &mut Fa<f64>,
    ldq: i32,
    iwork: &mut Fa<i32>,
    tau: &mut Fa<f64>,
    work: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = dgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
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
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        dgeqp3(p, n, b, ldb, iwork, tau, &mut w2_)?;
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
            if (b[(i, i)]).abs() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            dlaset(None, p, p, zero, zero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            dorg2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                dlaset(
                    None,
                    p - l,
                    n,
                    zero,
                    zero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            dgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, l, n - l, zero, zero, b, ldb);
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        dgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_)?;
        vput_(work, 0, w2_n, &w2_, &w2_o);
    }
    k = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (a[(i, i)]).abs() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        dorm2r(
            Side::Left,
            Trans::Transpose,
            m,
            l,
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            dlaset(None, m, m, zero, zero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            dorg2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            dlapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                dlaset(
                    None,
                    m - k,
                    n - l,
                    zero,
                    zero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            dgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                dormr2(
                    Side::Right,
                    Trans::Transpose,
                    n,
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            dlaset(None, k, (n - l) - k, zero, zero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            dgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                dorm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    Ok((k, l))
}

/// Complex Single Precision implementation of `cggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (zero, _one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut tau_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32;
    let mut k: i32;
    let mut l: i32;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = cgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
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
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
            if b[(i, i)].modulus() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            claset(None, p, p, czero, czero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            cung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                claset(
                    None,
                    p - l,
                    n,
                    czero,
                    czero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            cgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, l, n - l, czero, czero, b, ldb);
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
        cgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_, &mut w4_)?;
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if a[(i, i)].modulus() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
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
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            claset(None, m, m, czero, czero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            cung2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            clapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                claset(
                    None,
                    m - k,
                    n - l,
                    czero,
                    czero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            cgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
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
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, k, (n - l) - k, czero, czero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            cgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                cunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    a: &mut Fa<Complex<f32>>,
    lda: i32,
    b: &mut Fa<Complex<f32>>,
    ldb: i32,
    tola: f32,
    tolb: f32,
    u: &mut Fa<Complex<f32>>,
    ldu: i32,
    v: &mut Fa<Complex<f32>>,
    ldv: i32,
    q: &mut Fa<Complex<f32>>,
    ldq: i32,
    iwork: &mut Fa<i32>,
    rwork: &mut Fa<f32>,
    tau: &mut Fa<Complex<f32>>,
    work: &mut Fa<Complex<f32>>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, _one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = cgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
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
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        cgeqp3(p, n, b, ldb, iwork, tau, &mut w2_, &mut w4_)?;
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
            if b[(i, i)].modulus() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            claset(None, p, p, czero, czero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            cung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                claset(
                    None,
                    p - l,
                    n,
                    czero,
                    czero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            cgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, l, n - l, czero, czero, b, ldb);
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n - l))));
        let w4_o = w4_.clone();
        cgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_, &mut w4_)?;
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if a[(i, i)].modulus() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        cunm2r(
            Side::Left,
            Trans::ConjugateTranspose,
            m,
            l,
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            claset(None, m, m, czero, czero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            cung2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            clapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                claset(
                    None,
                    m - k,
                    n - l,
                    czero,
                    czero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            cgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                cunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            claset(None, k, (n - l) - k, czero, czero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            cgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                cunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    Ok((k, l))
}

/// Complex Double Precision implementation of `zggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (zero, _one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut u_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut tau_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let tau = &mut tau_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32;
    let mut k: i32;
    let mut l: i32;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = zgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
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
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
            if b[(i, i)].modulus() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            zlaset(None, p, p, czero, czero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            zung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                zlaset(
                    None,
                    p - l,
                    n,
                    czero,
                    czero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            zgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, l, n - l, czero, czero, b, ldb);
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
        zgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_, &mut w4_)?;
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if a[(i, i)].modulus() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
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
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            zlaset(None, m, m, czero, czero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            zung2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            zlapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                zlaset(
                    None,
                    m - k,
                    n - l,
                    czero,
                    czero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            zgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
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
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, k, (n - l) - k, czero, czero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            zgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                zunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zggsvp3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zggsvp3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    p: i32,
    n: i32,
    a: &mut Fa<Complex<f64>>,
    lda: i32,
    b: &mut Fa<Complex<f64>>,
    ldb: i32,
    tola: f64,
    tolb: f64,
    u: &mut Fa<Complex<f64>>,
    ldu: i32,
    v: &mut Fa<Complex<f64>>,
    ldv: i32,
    q: &mut Fa<Complex<f64>>,
    ldq: i32,
    iwork: &mut Fa<i32>,
    rwork: &mut Fa<f64>,
    tau: &mut Fa<Complex<f64>>,
    work: &mut Fa<Complex<f64>>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, _one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;
    let mut j: i32;
    let mut lwkopt: i32;
    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let forwrd: bool = true;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if p < 0 {
        info = -(5);
    } else if n < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(8);
    } else if ldb < imax(1, p) {
        info = -(10);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(24);
    }
    if info == 0 {
        {
            let q_ = zgeqp3_work_size(p, n);
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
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
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        zgeqp3(p, n, b, ldb, iwork, tau, &mut w2_, &mut w4_)?;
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
            if b[(i, i)].modulus() > tolb {
                l += 1;
            }

            i += st_;
        }
    }
    if wantv {
        {
            zlaset(None, p, p, czero, czero, v, ldv);
        }
        if p > 1 {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldv).max(1),
                    (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                        + (ldv).max(1)
                        - 1)
                        / (ldv).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((b.len() as i32 - (2 - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                            .min(v.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        p - 1,
                        n,
                        &MatRef::new(&b.get_data()[o0_..], l0_, l0_, c0_),
                        ldb,
                        &mut MatMut::new(&mut v.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, p)));
            let w2_o = w2_.clone();
            zung2r(p, p, imin(p, n), v, ldv, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, p)), &w2_, &w2_o);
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
    if p > l {
        {
            let (w2_ld, w2_c) = (
                (ldb).max(1),
                (((b.len() as i32 - ((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32))).max(1)
                    + (ldb).max(1)
                    - 1)
                    / (ldb).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((l + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                        .min(b.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n))) as usize,
                );
                zlaset(
                    None,
                    p - l,
                    n,
                    czero,
                    czero,
                    &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldb,
                );
            }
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
    if (p >= l) && (n != l) {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, l)));
            let w2_o = w2_.clone();
            zgerq2(l, n, b, ldb, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, l)), &w2_, &w2_o);
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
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
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, l, n - l, czero, czero, b, ldb);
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
        let w2_n = (lwork).min(64 * (m + n + p) + 4160).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n - l))));
        let w4_o = w4_.clone();
        zgeqp3(m, n - l, a, lda, iwork, tau, &mut w2_, &mut w4_)?;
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(m, n - l), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if a[(i, i)].modulus() > tola {
                k += 1;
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
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
        );
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        zunm2r(
            Side::Left,
            Trans::ConjugateTranspose,
            m,
            l,
            imin(m, n - l),
            a,
            lda,
            tau,
            &mut w2_,
            lda,
            &mut w4_,
        )?;
        mput_(
            a,
            1 - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
            w2_ld,
            i32::min(w2_c, i32::max(1, l)),
            &w2_,
            &w2_o,
        );
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if wantu {
        {
            zlaset(None, m, m, czero, czero, u, ldu);
        }
        if m > 1 {
            {
                let w2_ld = (lda).max(1);

                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                            .min(a.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, n - l),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, n - l))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        m - 1,
                        n - l,
                        &MatRef::new(&a.get_data()[o0_..], l0_, l0_, c0_),
                        lda,
                        &mut MatMut::new(&mut u.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu,
                    );
                }
            }
        }
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, m)));
            let w2_o = w2_.clone();
            zung2r(m, m, imin(m, n - l), u, ldu, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, m)), &w2_, &w2_o);
        }
    }
    if wantq {
        {
            zlapmt(forwrd, n, n - l, q, ldq, iwork);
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
    if m > k {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                        .min(a.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, n - l))) as usize,
                );
                zlaset(
                    None,
                    m - k,
                    n - l,
                    czero,
                    czero,
                    &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                    lda,
                );
            }
        }
    }
    if (n - l) > k {
        {
            let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, k)));
            let w2_o = w2_.clone();
            zgerq2(k, n - l, a, lda, tau, &mut w2_)?;
            vput_(work, 0, i32::min(w2_n, i32::max(1, k)), &w2_, &w2_o);
        }
        if wantq {
            {
                let w2_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                zunmr2(
                    Side::Right,
                    Trans::ConjugateTranspose,
                    n,
                    n - l,
                    k,
                    a,
                    lda,
                    tau,
                    q,
                    ldq,
                    &mut w2_,
                )?;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
        {
            zlaset(None, k, (n - l) - k, czero, czero, a, lda);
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
    if m > k {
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
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
            let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, l)));
            let w4_o = w4_.clone();
            zgeqr2(m - k, l, &mut w2_, lda, tau, &mut w4_)?;
            mput_(
                a,
                (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                w2_ld,
                i32::min(w2_c, i32::max(1, l)),
                &w2_,
                &w2_o,
            );
            vput_(work, 0, i32::min(w4_n, i32::max(1, l)), &w4_, &w4_o);
        }
        if wantu {
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + 1) - 1 + (((n - l) + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, imin(m - k, l)),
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
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
                );
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - 0).min(64 * (m + n + p) + 4160).max(1);
                let mut w6_ = vwin(work, 0, w6_n);
                let w6_o = w6_.clone();
                zunm2r(
                    Side::Right,
                    Trans::NoTranspose,
                    m,
                    m - k,
                    imin(m - k, l),
                    &w2_,
                    lda,
                    tau,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                mput_(
                    u,
                    1 - 1 + ((k + 1) - 1) * (u.get_shape()[0] as i32),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, m - k)),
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
    Ok((k, l))
}

/// Real Single Precision implementation of `sggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32;
    let k: i32;
    let l: i32;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f32;
    let mut temp: f32;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;

    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = sggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi(work[1_i32]);
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = sroundup_lwork(lwkopt);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    let anorm: f32 = {
        let ow2_ = 0;

        slange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let bnorm: f32 = {
        let ow2_ = 0;

        slange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let ulp: f32 = slamch(MachineParam::Precision);
    let unfl: f32 = slamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, (n + 1) - 1, w4_n);
        let w4_o = w4_.clone();
        let t_ = sggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(work, (n + 1) - 1, w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let _t_ = stgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, work, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                work[k + isub] = work[k + i];
                work[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = sroundup_lwork(lwkopt);
    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn sggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    a: &mut Fa<f32>,
    lda: i32,
    b: &mut Fa<f32>,
    ldb: i32,
    alpha: &mut Fa<f32>,
    beta: &mut Fa<f32>,
    u: &mut Fa<f32>,
    ldu: i32,
    v: &mut Fa<f32>,
    ldv: i32,
    q: &mut Fa<f32>,
    ldq: i32,
    work: &mut Fa<f32>,
    iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f32;
    let mut temp: f32;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;

    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = sggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi(work[1_i32]);
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = sroundup_lwork(lwkopt);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    let anorm: f32 = {
        let ow2_ = 0;

        slange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let bnorm: f32 = {
        let ow2_ = 0;

        slange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let ulp: f32 = slamch(MachineParam::Precision);
    let unfl: f32 = slamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, (n + 1) - 1, w4_n);
        let w4_o = w4_.clone();
        let t_ = sggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(work, (n + 1) - 1, w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = stgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, work, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                work[k + isub] = work[k + i];
                work[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = sroundup_lwork(lwkopt);
    Ok((k, l, info))
}

/// Real Double Precision implementation of `dggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32;
    let k: i32;
    let l: i32;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f64;
    let mut temp: f64;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;

    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = dggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi(work[1_i32]);
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = fr(lwkopt);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    let anorm: f64 = {
        let ow2_ = 0;

        dlange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let bnorm: f64 = {
        let ow2_ = 0;

        dlange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let ulp: f64 = dlamch(MachineParam::Precision);
    let unfl: f64 = dlamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, (n + 1) - 1, w4_n);
        let w4_o = w4_.clone();
        let t_ = dggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(work, (n + 1) - 1, w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let _t_ = dtgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, work, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                work[k + isub] = work[k + i];
                work[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = fr(lwkopt);
    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    a: &mut Fa<f64>,
    lda: i32,
    b: &mut Fa<f64>,
    ldb: i32,
    alpha: &mut Fa<f64>,
    beta: &mut Fa<f64>,
    u: &mut Fa<f64>,
    ldu: i32,
    v: &mut Fa<f64>,
    ldv: i32,
    q: &mut Fa<f64>,
    ldq: i32,
    work: &mut Fa<f64>,
    iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f64;
    let mut temp: f64;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;

    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = dggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi(work[1_i32]);
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = fr(lwkopt);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    let anorm: f64 = {
        let ow2_ = 0;

        dlange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let bnorm: f64 = {
        let ow2_ = 0;

        dlange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(work.get_data_mut(), ow2_),
        )
    };
    let ulp: f64 = dlamch(MachineParam::Precision);
    let unfl: f64 = dlamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (lwork - n).max(1);
        let mut w4_ = vwin(work, (n + 1) - 1, w4_n);
        let w4_o = w4_.clone();
        let t_ = dggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, work, &mut w4_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(work, (n + 1) - 1, w4_n, &w4_, &w4_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = dtgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, work, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = work[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = work[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                work[k + isub] = work[k + i];
                work[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = fr(lwkopt);
    Ok((k, l, info))
}

/// Complex Single Precision implementation of `cggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (zero, _one) = (R::zero(), R::one());
    let (czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32;
    let k: i32;
    let l: i32;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f32;
    let mut temp: f32;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;

    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = cggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi((work[1_i32]).real_part());
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    let anorm: f32 = {
        let ow2_ = 0;

        clange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let bnorm: f32 = {
        let ow2_ = 0;

        clange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let ulp: f32 = slamch(MachineParam::Precision);
    let unfl: f32 = slamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, (n + 1) - 1, w6_n);
        let w6_o = w6_.clone();
        let t_ = cggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, (n + 1) - 1, w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let _t_ = ctgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, rwork, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                rwork[k + isub] = rwork[k + i];
                rwork[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    a: &mut Fa<Complex<f32>>,
    lda: i32,
    b: &mut Fa<Complex<f32>>,
    ldb: i32,
    alpha: &mut Fa<f32>,
    beta: &mut Fa<f32>,
    u: &mut Fa<Complex<f32>>,
    ldu: i32,
    v: &mut Fa<Complex<f32>>,
    ldv: i32,
    q: &mut Fa<Complex<f32>>,
    ldq: i32,
    work: &mut Fa<Complex<f32>>,
    rwork: &mut Fa<f32>,
    iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f32;
    let mut temp: f32;
    let mut tola: f32 = zero;
    let mut tolb: f32 = zero;

    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = cggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi((work[1_i32]).real_part());
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    let anorm: f32 = {
        let ow2_ = 0;

        clange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let bnorm: f32 = {
        let ow2_ = 0;

        clange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let ulp: f32 = slamch(MachineParam::Precision);
    let unfl: f32 = slamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, (n + 1) - 1, w6_n);
        let w6_o = w6_.clone();
        let t_ = cggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, (n + 1) - 1, w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = ctgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        scopy(n, alpha, 1, rwork, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                rwork[k + isub] = rwork[k + i];
                rwork[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    Ok((k, l, info))
}

/// Complex Double Precision implementation of `zggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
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
    let (zero, _one) = (R::zero(), R::one());
    let (czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut b_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut alpha_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let alpha = &mut alpha_s;
    let mut beta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let beta = &mut beta_s;
    let mut u_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut q_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let q = &mut q_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32;
    let k: i32;
    let l: i32;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f64;
    let mut temp: f64;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;

    let lwork: i32 = -1;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = zggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi((work[1_i32]).real_part());
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    let anorm: f64 = {
        let ow2_ = 0;

        zlange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let bnorm: f64 = {
        let ow2_ = 0;

        zlange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let ulp: f64 = dlamch(MachineParam::Precision);
    let unfl: f64 = dlamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, (n + 1) - 1, w6_n);
        let w6_o = w6_.clone();
        let t_ = zggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, (n + 1) - 1, w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let _t_ = ztgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, rwork, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                rwork[k + isub] = rwork[k + i];
                rwork[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zggsvd3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zggsvd3(
    jobu: GsvdVec,
    jobv: GsvdVec,
    jobq: GsvdVec,
    m: i32,
    n: i32,
    p: i32,
    a: &mut Fa<Complex<f64>>,
    lda: i32,
    b: &mut Fa<Complex<f64>>,
    ldb: i32,
    alpha: &mut Fa<f64>,
    beta: &mut Fa<f64>,
    u: &mut Fa<Complex<f64>>,
    ldu: i32,
    v: &mut Fa<Complex<f64>>,
    ldv: i32,
    q: &mut Fa<Complex<f64>>,
    ldq: i32,
    work: &mut Fa<Complex<f64>>,
    rwork: &mut Fa<f64>,
    iwork: &mut Fa<i32>,
) -> Result<(i32, i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;
    let mut k: i32 = 0;
    let mut l: i32 = 0;

    let mut i: i32;

    let mut isub: i32;
    let mut j: i32;
    let mut lwkopt: i32;

    let mut smax: f64;
    let mut temp: f64;
    let mut tola: f64 = zero;
    let mut tolb: f64 = zero;

    let lwork: i32 = work.len() as i32;
    let wantu: bool = jobu == GsvdVec::Compute;
    let wantv: bool = jobv == GsvdVec::Compute;
    let wantq: bool = jobq == GsvdVec::Compute;
    let lquery: bool = lwork == -(1);
    lwkopt = 1;
    info = 0;
    if !(wantu || (jobu == GsvdVec::None)) {
        info = -(1);
    } else if !(wantv || (jobv == GsvdVec::None)) {
        info = -(2);
    } else if !(wantq || (jobq == GsvdVec::None)) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if p < 0 {
        info = -(6);
    } else if lda < imax(1, m) {
        info = -(10);
    } else if ldb < imax(1, p) {
        info = -(12);
    } else if (ldu < 1) || (wantu && (ldu < m)) {
        info = -(16);
    } else if (ldv < 1) || (wantv && (ldv < p)) {
        info = -(18);
    } else if (ldq < 1) || (wantq && (ldq < n)) {
        info = -(20);
    } else if (lwork < 1) && !(lquery) {
        info = -(22);
    }
    if info == 0 {
        {
            let q_ = zggsvp3_work_size(
                jobu, jobv, jobq, m, p, n, lda, ldb, tola, tolb, ldu, ldv, ldq,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            info = 0;
        }
        lwkopt = n + toi((work[1_i32]).real_part());
        lwkopt = imax(2 * n, lwkopt);
        lwkopt = imax(1, lwkopt);
        work[1_i32] = T::new(fr(lwkopt), zero);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    if lquery {
        {
            return Ok((k, l, info));
        }
    }
    let anorm: f64 = {
        let ow2_ = 0;

        zlange(
            Norm::One,
            m,
            n,
            a,
            lda,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let bnorm: f64 = {
        let ow2_ = 0;

        zlange(
            Norm::One,
            p,
            n,
            b,
            ldb,
            &mut wview(rwork.get_data_mut(), ow2_),
        )
    };
    let ulp: f64 = dlamch(MachineParam::Precision);
    let unfl: f64 = dlamch(MachineParam::SafeMin);
    tola = (fr(imax(m, n)) * fmax(anorm, unfl)) * ulp;
    tolb = (fr(imax(p, n)) * fmax(bnorm, unfl)) * ulp;
    {
        let w2_n = (iwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(iwork, 0, i32::min(w2_n, i32::max(1, n)));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (lwork - n).max(1);
        let mut w6_ = vwin(work, (n + 1) - 1, w6_n);
        let w6_o = w6_.clone();
        let t_ = zggsvp3(
            jobu, jobv, jobq, m, p, n, a, lda, b, ldb, tola, tolb, u, ldu, v, ldv, q, ldq,
            &mut w2_, &mut w4_, work, &mut w6_,
        )?;
        k = t_.0;
        l = t_.1;
        vput_(iwork, 0, i32::min(w2_n, i32::max(1, n)), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(work, (n + 1) - 1, w6_n, &w6_, &w6_o);
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = ztgsja(
            jobu, jobv, jobq, m, p, n, k, l, a, lda, b, ldb, tola, tolb, alpha, beta, u, ldu, v,
            ldv, q, ldq, &mut w2_,
        )?;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    {
        dcopy(n, alpha, 1, rwork, 1);
    }
    let ibnd: i32 = imin(l, m - k);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ibnd, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            isub = i;
            smax = rwork[k + i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), ibnd, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    temp = rwork[k + j];
                    if temp > smax {
                        isub = j;
                        smax = temp;
                    }

                    j += st_;
                }
            }
            if isub != i {
                rwork[k + isub] = rwork[k + i];
                rwork[k + i] = smax;
                iwork[k + i] = k + isub;
            } else {
                iwork[k + i] = k + i;
            }

            i += st_;
        }
    }
    work[1_i32] = T::new(fr(lwkopt), zero);
    Ok((k, l, info))
}
