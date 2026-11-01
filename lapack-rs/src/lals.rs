//! Divide-and-conquer least squares kernels: `lals0`, `lalsa`, `lalsd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lals0` applies back the multiplying factors of either the left or right singular vector matrix of a diagonal matrix appended by a row to the right hand side matrix `B` in solving the least squares problem using the divide-and-conquer SVD approach; `lalsa` is the intermediate step in solving the least squares problem by computing the SVD of the coefficient matrix in compact form; `lalsd` uses the singular value decomposition of `A` to solve the least squares problem of finding `X` to minimize the Euclidean norm of each column of `A*X - B`, where `A` is `n`-by-`n` upper bidiagonal.
//!
//! # Arguments
//! As in the reference; `work`/`iwork`/`rwork` are workspace arrays.
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `lals0`, `lalsa`: `Ok(())`; `lalsd`: `Ok((rank, info))` with a positive `info` when the SVD did not converge.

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
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::gemm::{dgemm, sgemm};
use crate::blas::gemv::gemv_s;
use crate::blas::gemv::{dgemv, sgemv};
use crate::blas::ger::ger_s;
use crate::blas::iamax::{idamax, isamax};
use crate::blas::nrm2::{dnrm2, snrm2};
use crate::blas::rot::{csrot, drot, srot, zdrot};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::blas::symv::symv;
use crate::blas::syr2::syr2;
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamc3::{dlamc3, slamc3};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::lartg::{dlartg, slartg};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::lasda::{dlasda, slasda};
use crate::lasdq::{dlasdq, slasdq};
use crate::lasdt::{dlasdt, slasdt};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::lasrt::{dlasrt, slasrt};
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
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `slals0`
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
pub fn slals0(
    icompq: i32,
    nl: i32,
    nr: i32,
    sqre: i32,
    nrhs: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut bx: &mut Fa<f32>,
    ldbx: i32,
    perm: &Fa<i32>,
    givptr: i32,
    givcol: &Fa<i32>,
    ldgcol: i32,
    givnum: &Fa<f32>,
    ldgnum: i32,
    poles: &Fa<f32>,
    difl: &Fa<f32>,
    difr: &Fa<f32>,
    z: &Fa<f32>,
    k: i32,
    c: f32,
    s: f32,
    mut work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut m: i32 = 0;
    let mut n: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut diflj: f32 = zero;
    let mut difrj: f32 = zero;
    let mut dj: f32 = zero;
    let mut dsigj: f32 = zero;
    let mut dsigjp: f32 = zero;
    let mut temp: f32 = zero;
    info = 0;
    n = ((nl + nr) + 1);
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (nl < 1) {
        info = -(2);
    } else if (nr < 1) {
        info = -(3);
    } else if ((sqre < 0) || (sqre > 1)) {
        info = -(4);
    } else if (nrhs < 1) {
        info = -(5);
    } else if (ldb < n) {
        info = -(7);
    } else if (ldbx < n) {
        info = -(9);
    } else if (givptr < 0) {
        info = -(11);
    } else if (ldgcol < n) {
        info = -(13);
    } else if (ldgnum < n) {
        info = -(15);
    } else if (k < 1) {
        info = -(20);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    m = (n + sqre);
    nlp1 = (nl + 1);
    if (icompq == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, givptr, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = swin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    srot(
                        nrhs,
                        &mut w2_,
                        i32::signum(ldb),
                        &mut w4_,
                        i32::signum(ldb),
                        givnum[(i, 2_i32)],
                        givnum[(i, 1_i32)],
                    );
                    sput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w2_,
                        &w2_o,
                    );
                    sput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let w2_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
            let mut w4_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_o = w4_.clone();
            scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
            sput_(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                    let mut w4_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_o = w4_.clone();
                    scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                    sput_(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        if (k == 1) {
            {
                let w2_ = swin(bx, 0, nrhs, ldbx);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, 0, nrhs, ldb);
                let w4_o = w4_.clone();
                scopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(b, 0, nrhs, ldb, &w4_, &w4_o);
            }
            if (z[1_i32] < zero) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = swin(b, 0, nrhs, ldb);
                    let w2_o = w2_.clone();
                    sscal(nrhs, lit(-1.0), &mut w2_, i32::signum(ldb));
                    sput_(b, 0, nrhs, ldb, &w2_, &w2_o);
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    diflj = difl[j];
                    dj = poles[(j, 1_i32)];
                    dsigj = -(poles[(j, 2_i32)]);
                    if (j < k) {
                        difrj = -(difr[(j, 1_i32)]);
                        dsigjp = -(poles[((j + 1), 2_i32)]);
                    }
                    if ((z[j] == zero) || (poles[(j, 2_i32)] == zero)) {
                        work[j] = zero;
                    } else {
                        work[j] =
                            -(((poles[(j, 2_i32)] * z[j]) / diflj) / (poles[(j, 2_i32)] + dj));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                work[i] = zero;
                            } else {
                                work[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = slamc3(poles[(i, 2_i32)], dsigj);
                                        r_
                                    } - diflj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                work[i] = zero;
                            } else {
                                work[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = slamc3(poles[(i, 2_i32)], dsigjp);
                                        r_
                                    } + difrj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    work[1_i32] = lit(-1.0);
                    temp = {
                        let w2_ = vwin(
                            work,
                            0,
                            i32::min(
                                work.len() as i32 - 0,
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = snrm2(k, &w2_, 1);
                        r_
                    };
                    {
                        let w2_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((ldb)))).max(1);
                        let mut w2_ =
                            swin(b, (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w2_o = w2_.clone();
                        sgemv(
                            Trans::Transpose,
                            k,
                            nrhs,
                            one,
                            bx,
                            ldbx,
                            work,
                            1,
                            zero,
                            &mut w2_,
                            i32::signum(ldb),
                        )?;
                        sput_(
                            b,
                            (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            nrhs,
                            ldb,
                            &w2_,
                            &w2_o,
                        );
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                temp,
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    j += st_;
                }
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldbx).max(1);

                let (w4_ld, w4_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    slacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &bx.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((bx.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldbx,
                        &mut MatMut::new(
                            &mut b.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldb,
                    );
                }
            }
        }
    } else {
        if (k == 1) {
            {
                let w2_ = swin(b, 0, nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(bx, 0, nrhs, ldbx);
                let w4_o = w4_.clone();
                scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(bx, 0, nrhs, ldbx, &w4_, &w4_o);
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    dsigj = poles[(j, 2_i32)];
                    if (z[j] == zero) {
                        work[j] = zero;
                    } else {
                        work[j] =
                            -(((z[j] / difl[j]) / (dsigj + poles[(j, 1_i32)])) / difr[(j, 2_i32)]);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                work[i] = zero;
                            } else {
                                work[i] = (((z[j]
                                    / ({
                                        let r_ = slamc3(dsigj, -(poles[((i + 1), 2_i32)]));
                                        r_
                                    } - difr[(i, 1_i32)]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                work[i] = zero;
                            } else {
                                work[i] = (((z[j]
                                    / ({
                                        let r_ = slamc3(dsigj, -(poles[(i, 2_i32)]));
                                        r_
                                    } - difl[i]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    {
                        let w2_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((ldbx)))).max(1);
                        let mut w2_ = swin(
                            bx,
                            (j - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                        );
                        let w2_o = w2_.clone();
                        sgemv(
                            Trans::Transpose,
                            k,
                            nrhs,
                            one,
                            b,
                            ldb,
                            work,
                            1,
                            zero,
                            &mut w2_,
                            i32::signum(ldbx),
                        )?;
                        sput_(
                            bx,
                            (j - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                            &w2_,
                            &w2_o,
                        );
                    }
                    j += st_;
                }
            }
        }
        if (sqre == 1) {
            {
                let w2_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_o = w4_.clone();
                scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w2_ = swin(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_o = w4_.clone();
                srot(
                    nrhs,
                    &mut w2_,
                    i32::signum(ldbx),
                    &mut w4_,
                    i32::signum(ldbx),
                    c,
                    s,
                );
                sput_(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w2_,
                    &w2_o,
                );
                sput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldbx).max(1),
                    (((bx.len() as i32 - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                        .max(1)
                        + (ldbx).max(1)
                        - 1)
                        / (ldbx).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    slacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &b.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((b.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldb,
                        &mut MatMut::new(
                            &mut bx.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldbx,
                    );
                }
            }
        }
        {
            let w2_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
            let mut w4_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_o = w4_.clone();
            scopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
            sput_(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
                &w4_,
                &w4_o,
            );
        }
        if (sqre == 1) {
            {
                let w2_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_o = w4_.clone();
                scopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(
                    b,
                    (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    nrhs,
                    ldb,
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    scopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (givptr, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = swin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    srot(
                        nrhs,
                        &mut w2_,
                        i32::signum(ldb),
                        &mut w4_,
                        i32::signum(ldb),
                        givnum[(i, 2_i32)],
                        -(givnum[(i, 1_i32)]),
                    );
                    sput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w2_,
                        &w2_o,
                    );
                    sput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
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

/// Real Double Precision implementation of `dlals0`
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
pub fn dlals0(
    icompq: i32,
    nl: i32,
    nr: i32,
    sqre: i32,
    nrhs: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut bx: &mut Fa<f64>,
    ldbx: i32,
    perm: &Fa<i32>,
    givptr: i32,
    givcol: &Fa<i32>,
    ldgcol: i32,
    givnum: &Fa<f64>,
    ldgnum: i32,
    poles: &Fa<f64>,
    difl: &Fa<f64>,
    difr: &Fa<f64>,
    z: &Fa<f64>,
    k: i32,
    c: f64,
    s: f64,
    mut work: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut m: i32 = 0;
    let mut n: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut diflj: f64 = zero;
    let mut difrj: f64 = zero;
    let mut dj: f64 = zero;
    let mut dsigj: f64 = zero;
    let mut dsigjp: f64 = zero;
    let mut temp: f64 = zero;
    info = 0;
    n = ((nl + nr) + 1);
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (nl < 1) {
        info = -(2);
    } else if (nr < 1) {
        info = -(3);
    } else if ((sqre < 0) || (sqre > 1)) {
        info = -(4);
    } else if (nrhs < 1) {
        info = -(5);
    } else if (ldb < n) {
        info = -(7);
    } else if (ldbx < n) {
        info = -(9);
    } else if (givptr < 0) {
        info = -(11);
    } else if (ldgcol < n) {
        info = -(13);
    } else if (ldgnum < n) {
        info = -(15);
    } else if (k < 1) {
        info = -(20);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    m = (n + sqre);
    nlp1 = (nl + 1);
    if (icompq == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, givptr, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = swin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    drot(
                        nrhs,
                        &mut w2_,
                        i32::signum(ldb),
                        &mut w4_,
                        i32::signum(ldb),
                        givnum[(i, 2_i32)],
                        givnum[(i, 1_i32)],
                    );
                    sput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w2_,
                        &w2_o,
                    );
                    sput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let w2_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
            let mut w4_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_o = w4_.clone();
            dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
            sput_(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                    let mut w4_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_o = w4_.clone();
                    dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                    sput_(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        if (k == 1) {
            {
                let w2_ = swin(bx, 0, nrhs, ldbx);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, 0, nrhs, ldb);
                let w4_o = w4_.clone();
                dcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(b, 0, nrhs, ldb, &w4_, &w4_o);
            }
            if (z[1_i32] < zero) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = swin(b, 0, nrhs, ldb);
                    let w2_o = w2_.clone();
                    dscal(nrhs, lit(-1.0), &mut w2_, i32::signum(ldb));
                    sput_(b, 0, nrhs, ldb, &w2_, &w2_o);
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    diflj = difl[j];
                    dj = poles[(j, 1_i32)];
                    dsigj = -(poles[(j, 2_i32)]);
                    if (j < k) {
                        difrj = -(difr[(j, 1_i32)]);
                        dsigjp = -(poles[((j + 1), 2_i32)]);
                    }
                    if ((z[j] == zero) || (poles[(j, 2_i32)] == zero)) {
                        work[j] = zero;
                    } else {
                        work[j] =
                            -(((poles[(j, 2_i32)] * z[j]) / diflj) / (poles[(j, 2_i32)] + dj));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                work[i] = zero;
                            } else {
                                work[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = dlamc3(poles[(i, 2_i32)], dsigj);
                                        r_
                                    } - diflj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                work[i] = zero;
                            } else {
                                work[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = dlamc3(poles[(i, 2_i32)], dsigjp);
                                        r_
                                    } + difrj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    work[1_i32] = lit(-1.0);
                    temp = {
                        let w2_ = vwin(
                            work,
                            0,
                            i32::min(
                                work.len() as i32 - 0,
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = dnrm2(k, &w2_, 1);
                        r_
                    };
                    {
                        let w2_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((ldb)))).max(1);
                        let mut w2_ =
                            swin(b, (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w2_o = w2_.clone();
                        dgemv(
                            Trans::Transpose,
                            k,
                            nrhs,
                            one,
                            bx,
                            ldbx,
                            work,
                            1,
                            zero,
                            &mut w2_,
                            i32::signum(ldb),
                        )?;
                        sput_(
                            b,
                            (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            nrhs,
                            ldb,
                            &w2_,
                            &w2_o,
                        );
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                temp,
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    j += st_;
                }
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldbx).max(1);

                let (w4_ld, w4_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    dlacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &bx.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((bx.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldbx,
                        &mut MatMut::new(
                            &mut b.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldb,
                    );
                }
            }
        }
    } else {
        if (k == 1) {
            {
                let w2_ = swin(b, 0, nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(bx, 0, nrhs, ldbx);
                let w4_o = w4_.clone();
                dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(bx, 0, nrhs, ldbx, &w4_, &w4_o);
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    dsigj = poles[(j, 2_i32)];
                    if (z[j] == zero) {
                        work[j] = zero;
                    } else {
                        work[j] =
                            -(((z[j] / difl[j]) / (dsigj + poles[(j, 1_i32)])) / difr[(j, 2_i32)]);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                work[i] = zero;
                            } else {
                                work[i] = (((z[j]
                                    / ({
                                        let r_ = dlamc3(dsigj, -(poles[((i + 1), 2_i32)]));
                                        r_
                                    } - difr[(i, 1_i32)]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                work[i] = zero;
                            } else {
                                work[i] = (((z[j]
                                    / ({
                                        let r_ = dlamc3(dsigj, -(poles[(i, 2_i32)]));
                                        r_
                                    } - difl[i]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    {
                        let w2_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((ldbx)))).max(1);
                        let mut w2_ = swin(
                            bx,
                            (j - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                        );
                        let w2_o = w2_.clone();
                        dgemv(
                            Trans::Transpose,
                            k,
                            nrhs,
                            one,
                            b,
                            ldb,
                            work,
                            1,
                            zero,
                            &mut w2_,
                            i32::signum(ldbx),
                        )?;
                        sput_(
                            bx,
                            (j - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                            &w2_,
                            &w2_o,
                        );
                    }
                    j += st_;
                }
            }
        }
        if (sqre == 1) {
            {
                let w2_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_o = w4_.clone();
                dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w2_ = swin(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_o = w4_.clone();
                drot(
                    nrhs,
                    &mut w2_,
                    i32::signum(ldbx),
                    &mut w4_,
                    i32::signum(ldbx),
                    c,
                    s,
                );
                sput_(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w2_,
                    &w2_o,
                );
                sput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldbx).max(1),
                    (((bx.len() as i32 - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                        .max(1)
                        + (ldbx).max(1)
                        - 1)
                        / (ldbx).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    dlacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &b.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((b.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldb,
                        &mut MatMut::new(
                            &mut bx.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldbx,
                    );
                }
            }
        }
        {
            let w2_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
            let mut w4_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_o = w4_.clone();
            dcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
            sput_(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
                &w4_,
                &w4_o,
            );
        }
        if (sqre == 1) {
            {
                let w2_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_o = w4_.clone();
                dcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(
                    b,
                    (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    nrhs,
                    ldb,
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    dcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (givptr, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = swin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    drot(
                        nrhs,
                        &mut w2_,
                        i32::signum(ldb),
                        &mut w4_,
                        i32::signum(ldb),
                        givnum[(i, 2_i32)],
                        -(givnum[(i, 1_i32)]),
                    );
                    sput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w2_,
                        &w2_o,
                    );
                    sput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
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

/// Complex Single Precision implementation of `clals0`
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
pub fn clals0(
    icompq: i32,
    nl: i32,
    nr: i32,
    sqre: i32,
    nrhs: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut bx: &mut Fa<Complex<f32>>,
    ldbx: i32,
    perm: &Fa<i32>,
    givptr: i32,
    givcol: &Fa<i32>,
    ldgcol: i32,
    givnum: &Fa<f32>,
    ldgnum: i32,
    poles: &Fa<f32>,
    difl: &Fa<f32>,
    difr: &Fa<f32>,
    z: &Fa<f32>,
    k: i32,
    c: f32,
    s: f32,
    mut rwork: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut jrow: i32 = 0;
    let mut m: i32 = 0;
    let mut n: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut diflj: f32 = zero;
    let mut difrj: f32 = zero;
    let mut dj: f32 = zero;
    let mut dsigj: f32 = zero;
    let mut dsigjp: f32 = zero;
    let mut temp: f32 = zero;
    info = 0;
    n = ((nl + nr) + 1);
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (nl < 1) {
        info = -(2);
    } else if (nr < 1) {
        info = -(3);
    } else if ((sqre < 0) || (sqre > 1)) {
        info = -(4);
    } else if (nrhs < 1) {
        info = -(5);
    } else if (ldb < n) {
        info = -(7);
    } else if (ldbx < n) {
        info = -(9);
    } else if (givptr < 0) {
        info = -(11);
    } else if (ldgcol < n) {
        info = -(13);
    } else if (ldgnum < n) {
        info = -(15);
    } else if (k < 1) {
        info = -(20);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    m = (n + sqre);
    nlp1 = (nl + 1);
    if (icompq == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, givptr, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w4_o = w4_.clone();
                    csrot(
                        nrhs,
                        &mut w2_,
                        ldb,
                        &mut w4_,
                        ldb,
                        givnum[(i, 2_i32)],
                        givnum[(i, 1_i32)],
                    );
                    vput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let w2_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
            let mut w4_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_o = w4_.clone();
            ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
            sput_(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                    let mut w4_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_o = w4_.clone();
                    ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                    sput_(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        if (k == 1) {
            {
                let w2_ = swin(bx, 0, nrhs, ldbx);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, 0, nrhs, ldb);
                let w4_o = w4_.clone();
                ccopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(b, 0, nrhs, ldb, &w4_, &w4_o);
            }
            if (z[1_i32] < zero) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w2_o = w2_.clone();
                    csscal(nrhs, lit(-1.0), &mut w2_, ldb);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w2_,
                        &w2_o,
                    );
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    diflj = difl[j];
                    dj = poles[(j, 1_i32)];
                    dsigj = -(poles[(j, 2_i32)]);
                    if (j < k) {
                        difrj = -(difr[(j, 1_i32)]);
                        dsigjp = -(poles[((j + 1), 2_i32)]);
                    }
                    if ((z[j] == zero) || (poles[(j, 2_i32)] == zero)) {
                        rwork[j] = zero;
                    } else {
                        rwork[j] =
                            -(((poles[(j, 2_i32)] * z[j]) / diflj) / (poles[(j, 2_i32)] + dj));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = slamc3(poles[(i, 2_i32)], dsigj);
                                        r_
                                    } - diflj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = slamc3(poles[(i, 2_i32)], dsigjp);
                                        r_
                                    } + difrj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    rwork[1_i32] = lit(-1.0);
                    temp = {
                        let w2_ = vwin(
                            rwork,
                            0,
                            i32::min(
                                rwork.len() as i32 - 0,
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = snrm2(k, &w2_, 1);
                        r_
                    };
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (bx[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (bx[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            b[(j, jcol)] = T::new(rwork[(jcol + k)], rwork[((jcol + k) + nrhs)]);
                            jcol += st_;
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                temp,
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    j += st_;
                }
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldbx).max(1);

                let (w4_ld, w4_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    clacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &bx.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((bx.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldbx,
                        &mut MatMut::new(
                            &mut b.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldb,
                    );
                }
            }
        }
    } else {
        if (k == 1) {
            {
                let w2_ = swin(b, 0, nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(bx, 0, nrhs, ldbx);
                let w4_o = w4_.clone();
                ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(bx, 0, nrhs, ldbx, &w4_, &w4_o);
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    dsigj = poles[(j, 2_i32)];
                    if (z[j] == zero) {
                        rwork[j] = zero;
                    } else {
                        rwork[j] =
                            -(((z[j] / difl[j]) / (dsigj + poles[(j, 1_i32)])) / difr[(j, 2_i32)]);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((z[j]
                                    / ({
                                        let r_ = slamc3(dsigj, -(poles[((i + 1), 2_i32)]));
                                        r_
                                    } - difr[(i, 1_i32)]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((z[j]
                                    / ({
                                        let r_ = slamc3(dsigj, -(poles[(i, 2_i32)]));
                                        r_
                                    } - difl[i]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            bx[(j, jcol)] = T::new(rwork[(jcol + k)], rwork[((jcol + k) + nrhs)]);
                            jcol += st_;
                        }
                    }
                    j += st_;
                }
            }
        }
        if (sqre == 1) {
            {
                let w2_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_o = w4_.clone();
                ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w2_ = vwin(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = vwin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                );
                let w4_o = w4_.clone();
                csrot(nrhs, &mut w2_, ldbx, &mut w4_, ldbx, c, s);
                vput_(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldbx).max(1),
                    (((bx.len() as i32 - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                        .max(1)
                        + (ldbx).max(1)
                        - 1)
                        / (ldbx).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    clacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &b.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((b.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldb,
                        &mut MatMut::new(
                            &mut bx.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldbx,
                    );
                }
            }
        }
        {
            let w2_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
            let mut w4_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_o = w4_.clone();
            ccopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
            sput_(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
                &w4_,
                &w4_o,
            );
        }
        if (sqre == 1) {
            {
                let w2_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_o = w4_.clone();
                ccopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(
                    b,
                    (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    nrhs,
                    ldb,
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    ccopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (givptr, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w4_o = w4_.clone();
                    csrot(
                        nrhs,
                        &mut w2_,
                        ldb,
                        &mut w4_,
                        ldb,
                        givnum[(i, 2_i32)],
                        -(givnum[(i, 1_i32)]),
                    );
                    vput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w4_,
                        &w4_o,
                    );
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

/// Complex Double Precision implementation of `zlals0`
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
pub fn zlals0(
    icompq: i32,
    nl: i32,
    nr: i32,
    sqre: i32,
    nrhs: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut bx: &mut Fa<Complex<f64>>,
    ldbx: i32,
    perm: &Fa<i32>,
    givptr: i32,
    givcol: &Fa<i32>,
    ldgcol: i32,
    givnum: &Fa<f64>,
    ldgnum: i32,
    poles: &Fa<f64>,
    difl: &Fa<f64>,
    difr: &Fa<f64>,
    z: &Fa<f64>,
    k: i32,
    c: f64,
    s: f64,
    mut rwork: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut jrow: i32 = 0;
    let mut m: i32 = 0;
    let mut n: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut diflj: f64 = zero;
    let mut difrj: f64 = zero;
    let mut dj: f64 = zero;
    let mut dsigj: f64 = zero;
    let mut dsigjp: f64 = zero;
    let mut temp: f64 = zero;
    info = 0;
    n = ((nl + nr) + 1);
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (nl < 1) {
        info = -(2);
    } else if (nr < 1) {
        info = -(3);
    } else if ((sqre < 0) || (sqre > 1)) {
        info = -(4);
    } else if (nrhs < 1) {
        info = -(5);
    } else if (ldb < n) {
        info = -(7);
    } else if (ldbx < n) {
        info = -(9);
    } else if (givptr < 0) {
        info = -(11);
    } else if (ldgcol < n) {
        info = -(13);
    } else if (ldgnum < n) {
        info = -(15);
    } else if (k < 1) {
        info = -(20);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    m = (n + sqre);
    nlp1 = (nl + 1);
    if (icompq == 0) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, givptr, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w4_o = w4_.clone();
                    zdrot(
                        nrhs,
                        &mut w2_,
                        ldb,
                        &mut w4_,
                        ldb,
                        givnum[(i, 2_i32)],
                        givnum[(i, 1_i32)],
                    );
                    vput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let w2_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
            let mut w4_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_o = w4_.clone();
            zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
            sput_(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                    let mut w4_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_o = w4_.clone();
                    zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                    sput_(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        if (k == 1) {
            {
                let w2_ = swin(bx, 0, nrhs, ldbx);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, 0, nrhs, ldb);
                let w4_o = w4_.clone();
                zcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(b, 0, nrhs, ldb, &w4_, &w4_o);
            }
            if (z[1_i32] < zero) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w2_o = w2_.clone();
                    zdscal(nrhs, lit(-1.0), &mut w2_, ldb);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w2_,
                        &w2_o,
                    );
                }
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    diflj = difl[j];
                    dj = poles[(j, 1_i32)];
                    dsigj = -(poles[(j, 2_i32)]);
                    if (j < k) {
                        difrj = -(difr[(j, 1_i32)]);
                        dsigjp = -(poles[((j + 1), 2_i32)]);
                    }
                    if ((z[j] == zero) || (poles[(j, 2_i32)] == zero)) {
                        rwork[j] = zero;
                    } else {
                        rwork[j] =
                            -(((poles[(j, 2_i32)] * z[j]) / diflj) / (poles[(j, 2_i32)] + dj));
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = dlamc3(poles[(i, 2_i32)], dsigj);
                                        r_
                                    } - diflj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if ((z[i] == zero) || (poles[(i, 2_i32)] == zero)) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((poles[(i, 2_i32)] * z[i])
                                    / ({
                                        let r_ = dlamc3(poles[(i, 2_i32)], dsigjp);
                                        r_
                                    } + difrj))
                                    / (poles[(i, 2_i32)] + dj));
                            }
                            i += st_;
                        }
                    }
                    rwork[1_i32] = lit(-1.0);
                    temp = {
                        let w2_ = vwin(
                            rwork,
                            0,
                            i32::min(
                                rwork.len() as i32 - 0,
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let r_ = dnrm2(k, &w2_, 1);
                        r_
                    };
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (bx[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (bx[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            b[(j, jcol)] = T::new(rwork[(jcol + k)], rwork[((jcol + k) + nrhs)]);
                            jcol += st_;
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (j - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                temp,
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    j += st_;
                }
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldbx).max(1);

                let (w4_ld, w4_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    zlacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &bx.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((bx.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldbx,
                        &mut MatMut::new(
                            &mut b.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldb,
                    );
                }
            }
        }
    } else {
        if (k == 1) {
            {
                let w2_ = swin(b, 0, nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(bx, 0, nrhs, ldbx);
                let w4_o = w4_.clone();
                zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(bx, 0, nrhs, ldbx, &w4_, &w4_o);
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    dsigj = poles[(j, 2_i32)];
                    if (z[j] == zero) {
                        rwork[j] = zero;
                    } else {
                        rwork[j] =
                            -(((z[j] / difl[j]) / (dsigj + poles[(j, 1_i32)])) / difr[(j, 2_i32)]);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((z[j]
                                    / ({
                                        let r_ = dlamc3(dsigj, -(poles[((i + 1), 2_i32)]));
                                        r_
                                    } - difr[(i, 1_i32)]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (z[j] == zero) {
                                rwork[i] = zero;
                            } else {
                                rwork[i] = (((z[j]
                                    / ({
                                        let r_ = dlamc3(dsigj, -(poles[(i, 2_i32)]));
                                        r_
                                    } - difl[i]))
                                    / (dsigj + poles[(i, 1_i32)]))
                                    / difr[(i, 2_i32)]);
                            }
                            i += st_;
                        }
                    }
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            ((1 + k) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    i = (k + (nrhs * 2));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    i = (i + 1);
                                    rwork[i] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (k).max(1);

                        let w4_ = vwin(
                            rwork,
                            (1 - 1),
                            i32::min(
                                rwork.len() as i32 - (1 - 1),
                                i32::max(1, 1 + ((k) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n = (1 + ((imax((k), (nrhs)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        {
                            let ao_ = (((1 + k) + (nrhs * 2)) - 1).max(0) as usize;
                            gemv_s(
                                Trans::Transpose,
                                k,
                                nrhs,
                                one,
                                rwork.get_data(),
                                ao_,
                                k,
                                w4_.get_data(),
                                0,
                                1,
                                zero,
                                w6_.get_data_mut(),
                                0,
                                1,
                            )?;
                        }
                        vput_(
                            rwork,
                            (((1 + k) + nrhs) - 1),
                            i32::min(w6_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            bx[(j, jcol)] = T::new(rwork[(jcol + k)], rwork[((jcol + k) + nrhs)]);
                            jcol += st_;
                        }
                    }
                    j += st_;
                }
            }
        }
        if (sqre == 1) {
            {
                let w2_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_o = w4_.clone();
                zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                sput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w2_ = vwin(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                let mut w4_ = vwin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                );
                let w4_o = w4_.clone();
                zdrot(nrhs, &mut w2_, ldbx, &mut w4_, ldbx, c, s);
                vput_(
                    bx,
                    (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldbx)))),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (k < imax(m, n)) {
            {
                let w2_ld = (ldb).max(1);

                let (w4_ld, w4_c) = (
                    (ldbx).max(1),
                    (((bx.len() as i32 - ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                        .max(1)
                        + (ldbx).max(1)
                        - 1)
                        / (ldbx).max(1))
                    .max(1),
                );

                {
                    let a0_ = ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                    let a1_ = ((k + 1) - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                    zlacpy(
                        None,
                        (n - k),
                        nrhs,
                        &MatRef::new(
                            &b.get_data()[a0_..],
                            (w2_ld) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((b.len() as i32
                                    - ((k + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nrhs)),
                            )) as usize,
                        ),
                        ldb,
                        &mut MatMut::new(
                            &mut bx.get_data_mut()[a1_..],
                            (w4_ld) as usize,
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                        ),
                        ldbx,
                    );
                }
            }
        }
        {
            let w2_ = swin(
                bx,
                (1 - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                nrhs,
                ldbx,
            );
            let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
            let mut w4_ = swin(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
            );
            let w4_o = w4_.clone();
            zcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
            sput_(
                b,
                (nlp1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                nrhs,
                ldb,
                &w4_,
                &w4_o,
            );
        }
        if (sqre == 1) {
            {
                let w2_ = swin(
                    bx,
                    (m - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                    nrhs,
                    ldbx,
                );
                let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                let mut w4_ = swin(b, (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                let w4_o = w4_.clone();
                zcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                sput_(
                    b,
                    (m - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    nrhs,
                    ldb,
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_ = swin(
                        bx,
                        (i - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                        nrhs,
                        ldbx,
                    );
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = swin(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                    );
                    let w4_o = w4_.clone();
                    zcopy(nrhs, &w2_, i32::signum(ldbx), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (perm[i] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (givptr, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                    );
                    let w4_o = w4_.clone();
                    zdrot(
                        nrhs,
                        &mut w2_,
                        ldb,
                        &mut w4_,
                        ldb,
                        givnum[(i, 2_i32)],
                        -(givnum[(i, 1_i32)]),
                    );
                    vput_(
                        b,
                        (givcol[(i, 2_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        b,
                        (givcol[(i, 1_i32)] - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                        &w4_,
                        &w4_o,
                    );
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

/// Real Single Precision implementation of `slalsa`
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
pub fn slalsa(
    icompq: i32,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut bx: &mut Fa<f32>,
    ldbx: i32,
    u: &Fa<f32>,
    ldu: i32,
    vt: &Fa<f32>,
    k: &Fa<i32>,
    difl: &Fa<f32>,
    difr: &Fa<f32>,
    z: &Fa<f32>,
    poles: &Fa<f32>,
    givptr: &Fa<i32>,
    givcol: &Fa<i32>,
    ldgcol: i32,
    perm: &Fa<i32>,
    givnum: &Fa<f32>,
    c: &Fa<f32>,
    s: &Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut ic: i32 = 0;
    let mut im1: i32 = 0;
    let mut inode: i32 = 0;
    let mut j: i32 = 0;
    let mut lf: i32 = 0;
    let mut ll: i32 = 0;
    let mut lvl: i32 = 0;
    let mut lvl2: i32 = 0;
    let mut nd: i32 = 0;
    let mut ndb1: i32 = 0;
    let mut ndiml: i32 = 0;
    let mut ndimr: i32 = 0;
    let mut nl: i32 = 0;
    let mut nlf: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrf: i32 = 0;
    let mut nrp1: i32 = 0;
    let mut sqre: i32 = 0;
    info = 0;
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (smlsiz < 3) {
        info = -(2);
    } else if (n < smlsiz) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if (ldb < n) {
        info = -(6);
    } else if (ldbx < n) {
        info = -(8);
    } else if (ldu < n) {
        info = -(10);
    } else if (ldgcol < n) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    inode = 1;
    ndiml = (inode + n);
    ndimr = (ndiml + n);
    {
        let w2_n = (n).max(1);
        let mut w2_ = vwin(iwork, (inode - 1), i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (n).max(1);
        let mut w4_ = vwin(iwork, (ndiml - 1), i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let w6_n = (n).max(1);
        let mut w6_ = vwin(iwork, (ndimr - 1), i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        slasdt(n, &mut nlvl, &mut nd, &mut w2_, &mut w4_, &mut w6_, smlsiz);
        vput_(
            iwork,
            (inode - 1),
            i32::min(w2_n, i32::max(1, (n))),
            &w2_,
            &w2_o,
        );
        vput_(
            iwork,
            (ndiml - 1),
            i32::min(w4_n, i32::max(1, (n))),
            &w4_,
            &w4_o,
        );
        vput_(
            iwork,
            (ndimr - 1),
            i32::min(w6_n, i32::max(1, (n))),
            &w6_,
            &w6_o,
        );
    }
    'l90: {
        'l50: {
            if (icompq == 1) {
                break 'l50;
            }
            ndb1 = ((nd + 1) / 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (i - 1);
                    ic = iwork[(inode + i1)];
                    nl = iwork[(ndiml + i1)];
                    nr = iwork[(ndimr + i1)];
                    nlf = (ic - nl);
                    nrf = (ic + 1);
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (ldb).max(1);

                        let (w6_ld, w6_c) = (
                            (ldbx).max(1),
                            (((bx.len() as i32
                                - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                .max(1)
                                + (ldbx).max(1)
                                - 1)
                                / (ldbx).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ =
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a2_ =
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nl,
                                nrhs,
                                nl,
                                one,
                                &MatRef::new(
                                    &u.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((u.len() as i32
                                            - (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max((nl), (nl))),
                                    )) as usize,
                                ),
                                ldu,
                                &MatRef::new(
                                    &b.get_data()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max((nrhs), (nl))),
                                    )) as usize,
                                ),
                                ldb,
                                zero,
                                &mut MatMut::new(
                                    &mut bx.get_data_mut()[a2_..],
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldbx,
                            )?;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (ldb).max(1);

                        let (w6_ld, w6_c) = (
                            (ldbx).max(1),
                            (((bx.len() as i32
                                - (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                .max(1)
                                + (ldbx).max(1)
                                - 1)
                                / (ldbx).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ =
                                (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a2_ =
                                (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nr,
                                nrhs,
                                nr,
                                one,
                                &MatRef::new(
                                    &u.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((u.len() as i32
                                            - (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max((nr), (nr))),
                                    )) as usize,
                                ),
                                ldu,
                                &MatRef::new(
                                    &b.get_data()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max((nrhs), (nr))),
                                    )) as usize,
                                ),
                                ldb,
                                zero,
                                &mut MatMut::new(
                                    &mut bx.get_data_mut()[a2_..],
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldbx,
                            )?;
                        }
                    }
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ic = iwork[((inode + i) - 1)];
                    {
                        let w2_ =
                            swin(b, (ic - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                        let mut w4_ = swin(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                        );
                        let w4_o = w4_.clone();
                        scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                        sput_(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                            &w4_,
                            &w4_o,
                        );
                    }
                    i += st_;
                }
            }
            j = i32::pow(2, (nlvl) as u32);
            sqre = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (nlvl, 1, -(1));
                lvl = lo_;
                while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                    lvl2 = ((2 * lvl) - 1);
                    if (lvl == 1) {
                        lf = 1;
                        ll = 1;
                    } else {
                        lf = i32::pow(2, (lvl - 1) as u32);
                        ll = ((2 * lf) - 1);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (lf, ll, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            im1 = (i - 1);
                            ic = iwork[(inode + im1)];
                            nl = iwork[(ndiml + im1)];
                            nr = iwork[(ndimr + im1)];
                            nlf = (ic - nl);
                            nrf = (ic + 1);
                            j = (j - 1);
                            {
                                let (w2_ld, w2_c) = (
                                    (ldbx).max(1),
                                    (((bx.len() as i32
                                        - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldbx).max(1)
                                        - 1)
                                        / (ldbx).max(1))
                                    .max(1),
                                );
                                let mut w2_ = mwin(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                );
                                let w2_o = w2_.clone();
                                let (w4_ld, w4_c) = (
                                    (ldb).max(1),
                                    (((b.len() as i32
                                        - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldb).max(1)
                                        - 1)
                                        / (ldb).max(1))
                                    .max(1),
                                );
                                let mut w4_ = mwin(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                );
                                let w4_o = w4_.clone();
                                let w6_ = vwin(
                                    perm,
                                    (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                    perm.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                );
                                let w8_ld = (ldgcol).max(1);
                                let w8_ = mwin(
                                    givcol,
                                    (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                    w8_ld,
                                    i32::min(
                                        ((givcol.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                            .max(1)
                                            + w8_ld
                                            - 1)
                                            / w8_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w10_ld = (ldu).max(1);
                                let w10_ = mwin(
                                    givnum,
                                    (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                    w10_ld,
                                    i32::min(
                                        ((givnum.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                            .max(1)
                                            + w10_ld
                                            - 1)
                                            / w10_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w12_ld = (ldu).max(1);
                                let w12_ = mwin(
                                    poles,
                                    (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                    w12_ld,
                                    i32::min(
                                        ((poles.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                            .max(1)
                                            + w12_ld
                                            - 1)
                                            / w12_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w14_ = vwin(
                                    difl,
                                    (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::min(
                                        difl.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w16_ld = (ldu).max(1);
                                let w16_ = mwin(
                                    difr,
                                    (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                    w16_ld,
                                    i32::min(
                                        ((difr.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                            .max(1)
                                            + w16_ld
                                            - 1)
                                            / w16_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w18_ = vwin(
                                    z,
                                    (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::min(
                                        z.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w20_n = (k[j]).max(1);
                                let mut w20_ = vwin(work, 0, i32::min(w20_n, i32::max(1, (k[j]))));
                                let w20_o = w20_.clone();
                                slals0(
                                    icompq, nl, nr, sqre, nrhs, &mut w2_, ldbx, &mut w4_, ldb,
                                    &w6_, givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_,
                                    &w18_, k[j], c[j], s[j], &mut w20_,
                                )?;
                                info = 0;
                                mput_(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                    &w2_,
                                    &w2_o,
                                );
                                mput_(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                    &w4_,
                                    &w4_o,
                                );
                                vput_(work, 0, i32::min(w20_n, i32::max(1, (k[j]))), &w20_, &w20_o);
                            }
                            i += st_;
                        }
                    }
                    lvl += st_;
                }
            }
            break 'l90;
        }

        j = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nlvl, 1);
            lvl = lo_;
            while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                lvl2 = ((2 * lvl) - 1);
                if (lvl == 1) {
                    lf = 1;
                    ll = 1;
                } else {
                    lf = i32::pow(2, (lvl - 1) as u32);
                    ll = ((2 * lf) - 1);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (ll, lf, -(1));
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        im1 = (i - 1);
                        ic = iwork[(inode + im1)];
                        nl = iwork[(ndiml + im1)];
                        nr = iwork[(ndimr + im1)];
                        nlf = (ic - nl);
                        nrf = (ic + 1);
                        if (i == ll) {
                            sqre = 0;
                        } else {
                            sqre = 1;
                        }
                        j = (j + 1);
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            let (w4_ld, w4_c) = (
                                (ldbx).max(1),
                                (((bx.len() as i32
                                    - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldbx).max(1)
                                    - 1)
                                    / (ldbx).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                            );
                            let w4_o = w4_.clone();
                            let w6_ = vwin(
                                perm,
                                (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                perm.len() as i32
                                    - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                            );
                            let w8_ld = (ldgcol).max(1);
                            let w8_ = mwin(
                                givcol,
                                (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                w8_ld,
                                i32::min(
                                    ((givcol.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                        .max(1)
                                        + w8_ld
                                        - 1)
                                        / w8_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w10_ld = (ldu).max(1);
                            let w10_ = mwin(
                                givnum,
                                (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                w10_ld,
                                i32::min(
                                    ((givnum.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                        .max(1)
                                        + w10_ld
                                        - 1)
                                        / w10_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w12_ld = (ldu).max(1);
                            let w12_ = mwin(
                                poles,
                                (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                w12_ld,
                                i32::min(
                                    ((poles.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                        .max(1)
                                        + w12_ld
                                        - 1)
                                        / w12_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w14_ = vwin(
                                difl,
                                (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                i32::min(
                                    difl.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w16_ld = (ldu).max(1);
                            let w16_ = mwin(
                                difr,
                                (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                w16_ld,
                                i32::min(
                                    ((difr.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                        .max(1)
                                        + w16_ld
                                        - 1)
                                        / w16_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w18_ = vwin(
                                z,
                                (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                i32::min(
                                    z.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w20_n = (k[j]).max(1);
                            let mut w20_ = vwin(work, 0, i32::min(w20_n, i32::max(1, (k[j]))));
                            let w20_o = w20_.clone();
                            slals0(
                                icompq, nl, nr, sqre, nrhs, &mut w2_, ldb, &mut w4_, ldbx, &w6_,
                                givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_, &w18_,
                                k[j], c[j], s[j], &mut w20_,
                            )?;
                            info = 0;
                            mput_(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                            mput_(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                                &w4_,
                                &w4_o,
                            );
                            vput_(work, 0, i32::min(w20_n, i32::max(1, (k[j]))), &w20_, &w20_o);
                        }
                        i += st_;
                    }
                }
                lvl += st_;
            }
        }
        ndb1 = ((nd + 1) / 2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                i1 = (i - 1);
                ic = iwork[(inode + i1)];
                nl = iwork[(ndiml + i1)];
                nr = iwork[(ndimr + i1)];
                nlp1 = (nl + 1);
                if (i == nd) {
                    nrp1 = nr;
                } else {
                    nrp1 = (nr + 1);
                }
                nlf = (ic - nl);
                nrf = (ic + 1);
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (ldb).max(1);

                    let (w6_ld, w6_c) = (
                        (ldbx).max(1),
                        (((bx.len() as i32 - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                            .max(1)
                            + (ldbx).max(1)
                            - 1)
                            / (ldbx).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize;
                        let a1_ = (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                        let a2_ = (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nlp1,
                            nrhs,
                            nlp1,
                            one,
                            &MatRef::new(
                                &vt.get_data()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((vt.len() as i32
                                        - (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nlp1), (nlp1))),
                                )) as usize,
                            ),
                            ldu,
                            &MatRef::new(
                                &b.get_data()[a1_..],
                                (w4_ld) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((b.len() as i32
                                        - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nlp1))),
                                )) as usize,
                            ),
                            ldb,
                            zero,
                            &mut MatMut::new(
                                &mut bx.get_data_mut()[a2_..],
                                (w6_ld) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            ldbx,
                        )?;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (ldb).max(1);

                    let (w6_ld, w6_c) = (
                        (ldbx).max(1),
                        (((bx.len() as i32 - (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                            .max(1)
                            + (ldbx).max(1)
                            - 1)
                            / (ldbx).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize;
                        let a1_ = (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                        let a2_ = (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nrp1,
                            nrhs,
                            nrp1,
                            one,
                            &MatRef::new(
                                &vt.get_data()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((vt.len() as i32
                                        - (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nrp1), (nrp1))),
                                )) as usize,
                            ),
                            ldu,
                            &MatRef::new(
                                &b.get_data()[a1_..],
                                (w4_ld) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((b.len() as i32
                                        - (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nrp1))),
                                )) as usize,
                            ),
                            ldb,
                            zero,
                            &mut MatMut::new(
                                &mut bx.get_data_mut()[a2_..],
                                (w6_ld) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            ldbx,
                        )?;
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

/// Real Double Precision implementation of `dlalsa`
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
pub fn dlalsa(
    icompq: i32,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut bx: &mut Fa<f64>,
    ldbx: i32,
    u: &Fa<f64>,
    ldu: i32,
    vt: &Fa<f64>,
    k: &Fa<i32>,
    difl: &Fa<f64>,
    difr: &Fa<f64>,
    z: &Fa<f64>,
    poles: &Fa<f64>,
    givptr: &Fa<i32>,
    givcol: &Fa<i32>,
    ldgcol: i32,
    perm: &Fa<i32>,
    givnum: &Fa<f64>,
    c: &Fa<f64>,
    s: &Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut ic: i32 = 0;
    let mut im1: i32 = 0;
    let mut inode: i32 = 0;
    let mut j: i32 = 0;
    let mut lf: i32 = 0;
    let mut ll: i32 = 0;
    let mut lvl: i32 = 0;
    let mut lvl2: i32 = 0;
    let mut nd: i32 = 0;
    let mut ndb1: i32 = 0;
    let mut ndiml: i32 = 0;
    let mut ndimr: i32 = 0;
    let mut nl: i32 = 0;
    let mut nlf: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrf: i32 = 0;
    let mut nrp1: i32 = 0;
    let mut sqre: i32 = 0;
    info = 0;
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (smlsiz < 3) {
        info = -(2);
    } else if (n < smlsiz) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if (ldb < n) {
        info = -(6);
    } else if (ldbx < n) {
        info = -(8);
    } else if (ldu < n) {
        info = -(10);
    } else if (ldgcol < n) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    inode = 1;
    ndiml = (inode + n);
    ndimr = (ndiml + n);
    {
        let w2_n = (n).max(1);
        let mut w2_ = vwin(iwork, (inode - 1), i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (n).max(1);
        let mut w4_ = vwin(iwork, (ndiml - 1), i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let w6_n = (n).max(1);
        let mut w6_ = vwin(iwork, (ndimr - 1), i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        dlasdt(n, &mut nlvl, &mut nd, &mut w2_, &mut w4_, &mut w6_, smlsiz);
        vput_(
            iwork,
            (inode - 1),
            i32::min(w2_n, i32::max(1, (n))),
            &w2_,
            &w2_o,
        );
        vput_(
            iwork,
            (ndiml - 1),
            i32::min(w4_n, i32::max(1, (n))),
            &w4_,
            &w4_o,
        );
        vput_(
            iwork,
            (ndimr - 1),
            i32::min(w6_n, i32::max(1, (n))),
            &w6_,
            &w6_o,
        );
    }
    'l90: {
        'l50: {
            if (icompq == 1) {
                break 'l50;
            }
            ndb1 = ((nd + 1) / 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (i - 1);
                    ic = iwork[(inode + i1)];
                    nl = iwork[(ndiml + i1)];
                    nr = iwork[(ndimr + i1)];
                    nlf = (ic - nl);
                    nrf = (ic + 1);
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (ldb).max(1);

                        let (w6_ld, w6_c) = (
                            (ldbx).max(1),
                            (((bx.len() as i32
                                - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                .max(1)
                                + (ldbx).max(1)
                                - 1)
                                / (ldbx).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ =
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a2_ =
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nl,
                                nrhs,
                                nl,
                                one,
                                &MatRef::new(
                                    &u.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((u.len() as i32
                                            - (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max((nl), (nl))),
                                    )) as usize,
                                ),
                                ldu,
                                &MatRef::new(
                                    &b.get_data()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max((nrhs), (nl))),
                                    )) as usize,
                                ),
                                ldb,
                                zero,
                                &mut MatMut::new(
                                    &mut bx.get_data_mut()[a2_..],
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldbx,
                            )?;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (ldb).max(1);

                        let (w6_ld, w6_c) = (
                            (ldbx).max(1),
                            (((bx.len() as i32
                                - (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                .max(1)
                                + (ldbx).max(1)
                                - 1)
                                / (ldbx).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ =
                                (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a2_ =
                                (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nr,
                                nrhs,
                                nr,
                                one,
                                &MatRef::new(
                                    &u.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((u.len() as i32
                                            - (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, i32::max((nr), (nr))),
                                    )) as usize,
                                ),
                                ldu,
                                &MatRef::new(
                                    &b.get_data()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w4_ld
                                            - 1)
                                            / w4_ld,
                                        i32::max(1, i32::max((nrhs), (nr))),
                                    )) as usize,
                                ),
                                ldb,
                                zero,
                                &mut MatMut::new(
                                    &mut bx.get_data_mut()[a2_..],
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldbx,
                            )?;
                        }
                    }
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ic = iwork[((inode + i) - 1)];
                    {
                        let w2_ =
                            swin(b, (ic - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                        let mut w4_ = swin(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                        );
                        let w4_o = w4_.clone();
                        dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                        sput_(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                            &w4_,
                            &w4_o,
                        );
                    }
                    i += st_;
                }
            }
            j = i32::pow(2, (nlvl) as u32);
            sqre = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (nlvl, 1, -(1));
                lvl = lo_;
                while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                    lvl2 = ((2 * lvl) - 1);
                    if (lvl == 1) {
                        lf = 1;
                        ll = 1;
                    } else {
                        lf = i32::pow(2, (lvl - 1) as u32);
                        ll = ((2 * lf) - 1);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (lf, ll, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            im1 = (i - 1);
                            ic = iwork[(inode + im1)];
                            nl = iwork[(ndiml + im1)];
                            nr = iwork[(ndimr + im1)];
                            nlf = (ic - nl);
                            nrf = (ic + 1);
                            j = (j - 1);
                            {
                                let (w2_ld, w2_c) = (
                                    (ldbx).max(1),
                                    (((bx.len() as i32
                                        - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldbx).max(1)
                                        - 1)
                                        / (ldbx).max(1))
                                    .max(1),
                                );
                                let mut w2_ = mwin(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                );
                                let w2_o = w2_.clone();
                                let (w4_ld, w4_c) = (
                                    (ldb).max(1),
                                    (((b.len() as i32
                                        - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldb).max(1)
                                        - 1)
                                        / (ldb).max(1))
                                    .max(1),
                                );
                                let mut w4_ = mwin(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                );
                                let w4_o = w4_.clone();
                                let w6_ = vwin(
                                    perm,
                                    (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                    perm.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                );
                                let w8_ld = (ldgcol).max(1);
                                let w8_ = mwin(
                                    givcol,
                                    (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                    w8_ld,
                                    i32::min(
                                        ((givcol.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                            .max(1)
                                            + w8_ld
                                            - 1)
                                            / w8_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w10_ld = (ldu).max(1);
                                let w10_ = mwin(
                                    givnum,
                                    (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                    w10_ld,
                                    i32::min(
                                        ((givnum.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                            .max(1)
                                            + w10_ld
                                            - 1)
                                            / w10_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w12_ld = (ldu).max(1);
                                let w12_ = mwin(
                                    poles,
                                    (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                    w12_ld,
                                    i32::min(
                                        ((poles.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                            .max(1)
                                            + w12_ld
                                            - 1)
                                            / w12_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w14_ = vwin(
                                    difl,
                                    (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::min(
                                        difl.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w16_ld = (ldu).max(1);
                                let w16_ = mwin(
                                    difr,
                                    (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                    w16_ld,
                                    i32::min(
                                        ((difr.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                            .max(1)
                                            + w16_ld
                                            - 1)
                                            / w16_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w18_ = vwin(
                                    z,
                                    (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::min(
                                        z.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w20_n = (k[j]).max(1);
                                let mut w20_ = vwin(work, 0, i32::min(w20_n, i32::max(1, (k[j]))));
                                let w20_o = w20_.clone();
                                dlals0(
                                    icompq, nl, nr, sqre, nrhs, &mut w2_, ldbx, &mut w4_, ldb,
                                    &w6_, givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_,
                                    &w18_, k[j], c[j], s[j], &mut w20_,
                                )?;
                                info = 0;
                                mput_(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                    &w2_,
                                    &w2_o,
                                );
                                mput_(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                    &w4_,
                                    &w4_o,
                                );
                                vput_(work, 0, i32::min(w20_n, i32::max(1, (k[j]))), &w20_, &w20_o);
                            }
                            i += st_;
                        }
                    }
                    lvl += st_;
                }
            }
            break 'l90;
        }

        j = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nlvl, 1);
            lvl = lo_;
            while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                lvl2 = ((2 * lvl) - 1);
                if (lvl == 1) {
                    lf = 1;
                    ll = 1;
                } else {
                    lf = i32::pow(2, (lvl - 1) as u32);
                    ll = ((2 * lf) - 1);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (ll, lf, -(1));
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        im1 = (i - 1);
                        ic = iwork[(inode + im1)];
                        nl = iwork[(ndiml + im1)];
                        nr = iwork[(ndimr + im1)];
                        nlf = (ic - nl);
                        nrf = (ic + 1);
                        if (i == ll) {
                            sqre = 0;
                        } else {
                            sqre = 1;
                        }
                        j = (j + 1);
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            let (w4_ld, w4_c) = (
                                (ldbx).max(1),
                                (((bx.len() as i32
                                    - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldbx).max(1)
                                    - 1)
                                    / (ldbx).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                            );
                            let w4_o = w4_.clone();
                            let w6_ = vwin(
                                perm,
                                (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                perm.len() as i32
                                    - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                            );
                            let w8_ld = (ldgcol).max(1);
                            let w8_ = mwin(
                                givcol,
                                (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                w8_ld,
                                i32::min(
                                    ((givcol.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                        .max(1)
                                        + w8_ld
                                        - 1)
                                        / w8_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w10_ld = (ldu).max(1);
                            let w10_ = mwin(
                                givnum,
                                (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                w10_ld,
                                i32::min(
                                    ((givnum.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                        .max(1)
                                        + w10_ld
                                        - 1)
                                        / w10_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w12_ld = (ldu).max(1);
                            let w12_ = mwin(
                                poles,
                                (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                w12_ld,
                                i32::min(
                                    ((poles.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                        .max(1)
                                        + w12_ld
                                        - 1)
                                        / w12_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w14_ = vwin(
                                difl,
                                (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                i32::min(
                                    difl.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w16_ld = (ldu).max(1);
                            let w16_ = mwin(
                                difr,
                                (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                w16_ld,
                                i32::min(
                                    ((difr.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                        .max(1)
                                        + w16_ld
                                        - 1)
                                        / w16_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w18_ = vwin(
                                z,
                                (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                i32::min(
                                    z.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w20_n = (k[j]).max(1);
                            let mut w20_ = vwin(work, 0, i32::min(w20_n, i32::max(1, (k[j]))));
                            let w20_o = w20_.clone();
                            dlals0(
                                icompq, nl, nr, sqre, nrhs, &mut w2_, ldb, &mut w4_, ldbx, &w6_,
                                givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_, &w18_,
                                k[j], c[j], s[j], &mut w20_,
                            )?;
                            info = 0;
                            mput_(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                            mput_(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                                &w4_,
                                &w4_o,
                            );
                            vput_(work, 0, i32::min(w20_n, i32::max(1, (k[j]))), &w20_, &w20_o);
                        }
                        i += st_;
                    }
                }
                lvl += st_;
            }
        }
        ndb1 = ((nd + 1) / 2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                i1 = (i - 1);
                ic = iwork[(inode + i1)];
                nl = iwork[(ndiml + i1)];
                nr = iwork[(ndimr + i1)];
                nlp1 = (nl + 1);
                if (i == nd) {
                    nrp1 = nr;
                } else {
                    nrp1 = (nr + 1);
                }
                nlf = (ic - nl);
                nrf = (ic + 1);
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (ldb).max(1);

                    let (w6_ld, w6_c) = (
                        (ldbx).max(1),
                        (((bx.len() as i32 - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                            .max(1)
                            + (ldbx).max(1)
                            - 1)
                            / (ldbx).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize;
                        let a1_ = (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                        let a2_ = (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nlp1,
                            nrhs,
                            nlp1,
                            one,
                            &MatRef::new(
                                &vt.get_data()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((vt.len() as i32
                                        - (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nlp1), (nlp1))),
                                )) as usize,
                            ),
                            ldu,
                            &MatRef::new(
                                &b.get_data()[a1_..],
                                (w4_ld) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((b.len() as i32
                                        - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nlp1))),
                                )) as usize,
                            ),
                            ldb,
                            zero,
                            &mut MatMut::new(
                                &mut bx.get_data_mut()[a2_..],
                                (w6_ld) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            ldbx,
                        )?;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (ldb).max(1);

                    let (w6_ld, w6_c) = (
                        (ldbx).max(1),
                        (((bx.len() as i32 - (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                            .max(1)
                            + (ldbx).max(1)
                            - 1)
                            / (ldbx).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize;
                        let a1_ = (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                        let a2_ = (nrf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)).max(0) as usize;
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nrp1,
                            nrhs,
                            nrp1,
                            one,
                            &MatRef::new(
                                &vt.get_data()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((vt.len() as i32
                                        - (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nrp1), (nrp1))),
                                )) as usize,
                            ),
                            ldu,
                            &MatRef::new(
                                &b.get_data()[a1_..],
                                (w4_ld) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((b.len() as i32
                                        - (nrf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nrp1))),
                                )) as usize,
                            ),
                            ldb,
                            zero,
                            &mut MatMut::new(
                                &mut bx.get_data_mut()[a2_..],
                                (w6_ld) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            ldbx,
                        )?;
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

/// Complex Single Precision implementation of `clalsa`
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
pub fn clalsa(
    icompq: i32,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut bx: &mut Fa<Complex<f32>>,
    ldbx: i32,
    u: &Fa<f32>,
    ldu: i32,
    vt: &Fa<f32>,
    k: &Fa<i32>,
    difl: &Fa<f32>,
    difr: &Fa<f32>,
    z: &Fa<f32>,
    poles: &Fa<f32>,
    givptr: &Fa<i32>,
    givcol: &Fa<i32>,
    ldgcol: i32,
    perm: &Fa<i32>,
    givnum: &Fa<f32>,
    c: &Fa<f32>,
    s: &Fa<f32>,
    mut rwork: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut ic: i32 = 0;
    let mut im1: i32 = 0;
    let mut inode: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut jimag: i32 = 0;
    let mut jreal: i32 = 0;
    let mut jrow: i32 = 0;
    let mut lf: i32 = 0;
    let mut ll: i32 = 0;
    let mut lvl: i32 = 0;
    let mut lvl2: i32 = 0;
    let mut nd: i32 = 0;
    let mut ndb1: i32 = 0;
    let mut ndiml: i32 = 0;
    let mut ndimr: i32 = 0;
    let mut nl: i32 = 0;
    let mut nlf: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrf: i32 = 0;
    let mut nrp1: i32 = 0;
    let mut sqre: i32 = 0;
    info = 0;
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (smlsiz < 3) {
        info = -(2);
    } else if (n < smlsiz) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if (ldb < n) {
        info = -(6);
    } else if (ldbx < n) {
        info = -(8);
    } else if (ldu < n) {
        info = -(10);
    } else if (ldgcol < n) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    inode = 1;
    ndiml = (inode + n);
    ndimr = (ndiml + n);
    {
        let w2_n = (n).max(1);
        let mut w2_ = vwin(iwork, (inode - 1), i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (n).max(1);
        let mut w4_ = vwin(iwork, (ndiml - 1), i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let w6_n = (n).max(1);
        let mut w6_ = vwin(iwork, (ndimr - 1), i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        slasdt(n, &mut nlvl, &mut nd, &mut w2_, &mut w4_, &mut w6_, smlsiz);
        vput_(
            iwork,
            (inode - 1),
            i32::min(w2_n, i32::max(1, (n))),
            &w2_,
            &w2_o,
        );
        vput_(
            iwork,
            (ndiml - 1),
            i32::min(w4_n, i32::max(1, (n))),
            &w4_,
            &w4_o,
        );
        vput_(
            iwork,
            (ndimr - 1),
            i32::min(w6_n, i32::max(1, (n))),
            &w6_,
            &w6_o,
        );
    }
    'l330: {
        'l170: {
            if (icompq == 1) {
                break 'l170;
            }
            ndb1 = ((nd + 1) / 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (i - 1);
                    ic = iwork[(inode + i1)];
                    nl = iwork[(ndiml + i1)];
                    nr = iwork[(ndimr + i1)];
                    nlf = (ic - nl);
                    nrf = (ic + 1);
                    j = ((nl * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nl) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nl).max(1);

                        let (w6_ld, w6_c) = (
                            (nl).max(1),
                            (((rwork.len() as i32 - (1 - 1)).max(1) + (nl).max(1) - 1)
                                / (nl).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nl), (nl))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nl * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nl * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nl))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                (1 - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nl,
                                nrhs,
                                nl,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nl,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nl,
                            )?;
                        }
                    }
                    j = ((nl * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nl) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nl).max(1);

                        let (w6_ld, w6_c) = (
                            (nl).max(1),
                            (((rwork.len() as i32 - ((1 + (nl * nrhs)) - 1)).max(1) + (nl).max(1)
                                - 1)
                                / (nl).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nl), (nl))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nl * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nl * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nl))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                ((1 + (nl * nrhs)) - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nl,
                                nrhs,
                                nl,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nl,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nl,
                            )?;
                        }
                    }
                    jreal = 0;
                    jimag = (nl * nrhs);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nl) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    jreal = (jreal + 1);
                                    jimag = (jimag + 1);
                                    bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    j = ((nr * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nr) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nr).max(1);

                        let (w6_ld, w6_c) = (
                            (nr).max(1),
                            (((rwork.len() as i32 - (1 - 1)).max(1) + (nr).max(1) - 1)
                                / (nr).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nr), (nr))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nr * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nr * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nr))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                (1 - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nr,
                                nrhs,
                                nr,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nr,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nr,
                            )?;
                        }
                    }
                    j = ((nr * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nr) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nr).max(1);

                        let (w6_ld, w6_c) = (
                            (nr).max(1),
                            (((rwork.len() as i32 - ((1 + (nr * nrhs)) - 1)).max(1) + (nr).max(1)
                                - 1)
                                / (nr).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nr), (nr))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nr * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nr * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nr))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                ((1 + (nr * nrhs)) - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nr,
                                nrhs,
                                nr,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nr,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nr,
                            )?;
                        }
                    }
                    jreal = 0;
                    jimag = (nr * nrhs);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nr) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    jreal = (jreal + 1);
                                    jimag = (jimag + 1);
                                    bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ic = iwork[((inode + i) - 1)];
                    {
                        let w2_ =
                            swin(b, (ic - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                        let mut w4_ = swin(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                        );
                        let w4_o = w4_.clone();
                        ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                        sput_(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                            &w4_,
                            &w4_o,
                        );
                    }
                    i += st_;
                }
            }
            j = i32::pow(2, (nlvl) as u32);
            sqre = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (nlvl, 1, -(1));
                lvl = lo_;
                while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                    lvl2 = ((2 * lvl) - 1);
                    if (lvl == 1) {
                        lf = 1;
                        ll = 1;
                    } else {
                        lf = i32::pow(2, (lvl - 1) as u32);
                        ll = ((2 * lf) - 1);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (lf, ll, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            im1 = (i - 1);
                            ic = iwork[(inode + im1)];
                            nl = iwork[(ndiml + im1)];
                            nr = iwork[(ndimr + im1)];
                            nlf = (ic - nl);
                            nrf = (ic + 1);
                            j = (j - 1);
                            {
                                let (w2_ld, w2_c) = (
                                    (ldbx).max(1),
                                    (((bx.len() as i32
                                        - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldbx).max(1)
                                        - 1)
                                        / (ldbx).max(1))
                                    .max(1),
                                );
                                let mut w2_ = mwin(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                );
                                let w2_o = w2_.clone();
                                let (w4_ld, w4_c) = (
                                    (ldb).max(1),
                                    (((b.len() as i32
                                        - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldb).max(1)
                                        - 1)
                                        / (ldb).max(1))
                                    .max(1),
                                );
                                let mut w4_ = mwin(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                );
                                let w4_o = w4_.clone();
                                let w6_ = vwin(
                                    perm,
                                    (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                    perm.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                );
                                let w8_ld = (ldgcol).max(1);
                                let w8_ = mwin(
                                    givcol,
                                    (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                    w8_ld,
                                    i32::min(
                                        ((givcol.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                            .max(1)
                                            + w8_ld
                                            - 1)
                                            / w8_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w10_ld = (ldu).max(1);
                                let w10_ = mwin(
                                    givnum,
                                    (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                    w10_ld,
                                    i32::min(
                                        ((givnum.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                            .max(1)
                                            + w10_ld
                                            - 1)
                                            / w10_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w12_ld = (ldu).max(1);
                                let w12_ = mwin(
                                    poles,
                                    (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                    w12_ld,
                                    i32::min(
                                        ((poles.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                            .max(1)
                                            + w12_ld
                                            - 1)
                                            / w12_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w14_ = vwin(
                                    difl,
                                    (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::min(
                                        difl.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w16_ld = (ldu).max(1);
                                let w16_ = mwin(
                                    difr,
                                    (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                    w16_ld,
                                    i32::min(
                                        ((difr.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                            .max(1)
                                            + w16_ld
                                            - 1)
                                            / w16_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w18_ = vwin(
                                    z,
                                    (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::min(
                                        z.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w20_n = (((k[j]) * (1 + (nrhs))) + (2 * (nrhs))).max(1);
                                let mut w20_ = vwin(
                                    rwork,
                                    0,
                                    i32::min(
                                        w20_n,
                                        i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs)),
                                    ),
                                );
                                let w20_o = w20_.clone();
                                clals0(
                                    icompq, nl, nr, sqre, nrhs, &mut w2_, ldbx, &mut w4_, ldb,
                                    &w6_, givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_,
                                    &w18_, k[j], c[j], s[j], &mut w20_,
                                )?;
                                info = 0;
                                mput_(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                    &w2_,
                                    &w2_o,
                                );
                                mput_(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                    &w4_,
                                    &w4_o,
                                );
                                vput_(
                                    rwork,
                                    0,
                                    i32::min(
                                        w20_n,
                                        i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs)),
                                    ),
                                    &w20_,
                                    &w20_o,
                                );
                            }
                            i += st_;
                        }
                    }
                    lvl += st_;
                }
            }
            break 'l330;
        }

        j = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nlvl, 1);
            lvl = lo_;
            while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                lvl2 = ((2 * lvl) - 1);
                if (lvl == 1) {
                    lf = 1;
                    ll = 1;
                } else {
                    lf = i32::pow(2, (lvl - 1) as u32);
                    ll = ((2 * lf) - 1);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (ll, lf, -(1));
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        im1 = (i - 1);
                        ic = iwork[(inode + im1)];
                        nl = iwork[(ndiml + im1)];
                        nr = iwork[(ndimr + im1)];
                        nlf = (ic - nl);
                        nrf = (ic + 1);
                        if (i == ll) {
                            sqre = 0;
                        } else {
                            sqre = 1;
                        }
                        j = (j + 1);
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            let (w4_ld, w4_c) = (
                                (ldbx).max(1),
                                (((bx.len() as i32
                                    - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldbx).max(1)
                                    - 1)
                                    / (ldbx).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                            );
                            let w4_o = w4_.clone();
                            let w6_ = vwin(
                                perm,
                                (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                perm.len() as i32
                                    - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                            );
                            let w8_ld = (ldgcol).max(1);
                            let w8_ = mwin(
                                givcol,
                                (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                w8_ld,
                                i32::min(
                                    ((givcol.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                        .max(1)
                                        + w8_ld
                                        - 1)
                                        / w8_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w10_ld = (ldu).max(1);
                            let w10_ = mwin(
                                givnum,
                                (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                w10_ld,
                                i32::min(
                                    ((givnum.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                        .max(1)
                                        + w10_ld
                                        - 1)
                                        / w10_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w12_ld = (ldu).max(1);
                            let w12_ = mwin(
                                poles,
                                (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                w12_ld,
                                i32::min(
                                    ((poles.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                        .max(1)
                                        + w12_ld
                                        - 1)
                                        / w12_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w14_ = vwin(
                                difl,
                                (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                i32::min(
                                    difl.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w16_ld = (ldu).max(1);
                            let w16_ = mwin(
                                difr,
                                (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                w16_ld,
                                i32::min(
                                    ((difr.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                        .max(1)
                                        + w16_ld
                                        - 1)
                                        / w16_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w18_ = vwin(
                                z,
                                (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                i32::min(
                                    z.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w20_n = (((k[j]) * (1 + (nrhs))) + (2 * (nrhs))).max(1);
                            let mut w20_ = vwin(
                                rwork,
                                0,
                                i32::min(w20_n, i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs))),
                            );
                            let w20_o = w20_.clone();
                            clals0(
                                icompq, nl, nr, sqre, nrhs, &mut w2_, ldb, &mut w4_, ldbx, &w6_,
                                givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_, &w18_,
                                k[j], c[j], s[j], &mut w20_,
                            )?;
                            info = 0;
                            mput_(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                            mput_(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                                &w4_,
                                &w4_o,
                            );
                            vput_(
                                rwork,
                                0,
                                i32::min(w20_n, i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs))),
                                &w20_,
                                &w20_o,
                            );
                        }
                        i += st_;
                    }
                }
                lvl += st_;
            }
        }
        ndb1 = ((nd + 1) / 2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                i1 = (i - 1);
                ic = iwork[(inode + i1)];
                nl = iwork[(ndiml + i1)];
                nr = iwork[(ndimr + i1)];
                nlp1 = (nl + 1);
                if (i == nd) {
                    nrp1 = nr;
                } else {
                    nrp1 = (nr + 1);
                }
                nlf = (ic - nl);
                nrf = (ic + 1);
                j = ((nlp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nlp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).real_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nlp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nlp1).max(1),
                        (((rwork.len() as i32 - (1 - 1)).max(1) + (nlp1).max(1) - 1)
                            / (nlp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nlp1), (nlp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nlp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nlp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nlp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            (1 - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nlp1,
                            nrhs,
                            nlp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nlp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nlp1,
                        )?;
                    }
                }
                j = ((nlp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nlp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).imag_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nlp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nlp1).max(1),
                        (((rwork.len() as i32 - ((1 + (nlp1 * nrhs)) - 1)).max(1) + (nlp1).max(1)
                            - 1)
                            / (nlp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nlp1), (nlp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nlp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nlp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nlp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            ((1 + (nlp1 * nrhs)) - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nlp1,
                            nrhs,
                            nlp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nlp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nlp1,
                        )?;
                    }
                }
                jreal = 0;
                jimag = (nlp1 * nrhs);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nlp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                jimag = (jimag + 1);
                                bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                j = ((nrp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nrp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).real_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nrp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nrp1).max(1),
                        (((rwork.len() as i32 - (1 - 1)).max(1) + (nrp1).max(1) - 1)
                            / (nrp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nrp1), (nrp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nrp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nrp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nrp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            (1 - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nrp1,
                            nrhs,
                            nrp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nrp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nrp1,
                        )?;
                    }
                }
                j = ((nrp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nrp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).imag_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nrp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nrp1).max(1),
                        (((rwork.len() as i32 - ((1 + (nrp1 * nrhs)) - 1)).max(1) + (nrp1).max(1)
                            - 1)
                            / (nrp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nrp1), (nrp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nrp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nrp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nrp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            ((1 + (nrp1 * nrhs)) - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nrp1,
                            nrhs,
                            nrp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nrp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nrp1,
                        )?;
                    }
                }
                jreal = 0;
                jimag = (nrp1 * nrhs);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nrp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                jimag = (jimag + 1);
                                bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                jrow += st_;
                            }
                        }
                        jcol += st_;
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

/// Complex Double Precision implementation of `zlalsa`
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
pub fn zlalsa(
    icompq: i32,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut bx: &mut Fa<Complex<f64>>,
    ldbx: i32,
    u: &Fa<f64>,
    ldu: i32,
    vt: &Fa<f64>,
    k: &Fa<i32>,
    difl: &Fa<f64>,
    difr: &Fa<f64>,
    z: &Fa<f64>,
    poles: &Fa<f64>,
    givptr: &Fa<i32>,
    givcol: &Fa<i32>,
    ldgcol: i32,
    perm: &Fa<i32>,
    givnum: &Fa<f64>,
    c: &Fa<f64>,
    s: &Fa<f64>,
    mut rwork: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut i1: i32 = 0;
    let mut ic: i32 = 0;
    let mut im1: i32 = 0;
    let mut inode: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut jimag: i32 = 0;
    let mut jreal: i32 = 0;
    let mut jrow: i32 = 0;
    let mut lf: i32 = 0;
    let mut ll: i32 = 0;
    let mut lvl: i32 = 0;
    let mut lvl2: i32 = 0;
    let mut nd: i32 = 0;
    let mut ndb1: i32 = 0;
    let mut ndiml: i32 = 0;
    let mut ndimr: i32 = 0;
    let mut nl: i32 = 0;
    let mut nlf: i32 = 0;
    let mut nlp1: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nr: i32 = 0;
    let mut nrf: i32 = 0;
    let mut nrp1: i32 = 0;
    let mut sqre: i32 = 0;
    info = 0;
    if ((icompq < 0) || (icompq > 1)) {
        info = -(1);
    } else if (smlsiz < 3) {
        info = -(2);
    } else if (n < smlsiz) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if (ldb < n) {
        info = -(6);
    } else if (ldbx < n) {
        info = -(8);
    } else if (ldu < n) {
        info = -(10);
    } else if (ldgcol < n) {
        info = -(19);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    inode = 1;
    ndiml = (inode + n);
    ndimr = (ndiml + n);
    {
        let w2_n = (n).max(1);
        let mut w2_ = vwin(iwork, (inode - 1), i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (n).max(1);
        let mut w4_ = vwin(iwork, (ndiml - 1), i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let w6_n = (n).max(1);
        let mut w6_ = vwin(iwork, (ndimr - 1), i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        dlasdt(n, &mut nlvl, &mut nd, &mut w2_, &mut w4_, &mut w6_, smlsiz);
        vput_(
            iwork,
            (inode - 1),
            i32::min(w2_n, i32::max(1, (n))),
            &w2_,
            &w2_o,
        );
        vput_(
            iwork,
            (ndiml - 1),
            i32::min(w4_n, i32::max(1, (n))),
            &w4_,
            &w4_o,
        );
        vput_(
            iwork,
            (ndimr - 1),
            i32::min(w6_n, i32::max(1, (n))),
            &w6_,
            &w6_o,
        );
    }
    'l330: {
        'l170: {
            if (icompq == 1) {
                break 'l170;
            }
            ndb1 = ((nd + 1) / 2);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    i1 = (i - 1);
                    ic = iwork[(inode + i1)];
                    nl = iwork[(ndiml + i1)];
                    nr = iwork[(ndimr + i1)];
                    nlf = (ic - nl);
                    nrf = (ic + 1);
                    j = ((nl * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nl) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nl).max(1);

                        let (w6_ld, w6_c) = (
                            (nl).max(1),
                            (((rwork.len() as i32 - (1 - 1)).max(1) + (nl).max(1) - 1)
                                / (nl).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nl), (nl))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nl * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nl * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nl))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                (1 - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nl,
                                nrhs,
                                nl,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nl,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nl,
                            )?;
                        }
                    }
                    j = ((nl * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nl) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nl).max(1);

                        let (w6_ld, w6_c) = (
                            (nl).max(1),
                            (((rwork.len() as i32 - ((1 + (nl * nrhs)) - 1)).max(1) + (nl).max(1)
                                - 1)
                                / (nl).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nlf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nl), (nl))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nl * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nl * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nl))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                ((1 + (nl * nrhs)) - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nl,
                                nrhs,
                                nl,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nl,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nl,
                            )?;
                        }
                    }
                    jreal = 0;
                    jimag = (nl * nrhs);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nl) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    jreal = (jreal + 1);
                                    jimag = (jimag + 1);
                                    bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    j = ((nr * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nr) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nr).max(1);

                        let (w6_ld, w6_c) = (
                            (nr).max(1),
                            (((rwork.len() as i32 - (1 - 1)).max(1) + (nr).max(1) - 1)
                                / (nr).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nr), (nr))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nr * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nr * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nr))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                (1 - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nr,
                                nrhs,
                                nr,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nr,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nr,
                            )?;
                        }
                    }
                    j = ((nr * nrhs) * 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nr) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);

                        let w4_ld = (nr).max(1);

                        let (w6_ld, w6_c) = (
                            (nr).max(1),
                            (((rwork.len() as i32 - ((1 + (nr * nrhs)) - 1)).max(1) + (nr).max(1)
                                - 1)
                                / (nr).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(
                                    ((u.len() as i32
                                        - (nrf - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((nr), (nr))),
                                )) as usize,
                            );
                            let (o1_, l1_, c1_) = (
                                ((1 + ((nr * nrhs) * 2)) - 1).max(0) as usize,
                                (w4_ld) as usize,
                                (i32::min(
                                    ((rwork.len() as i32 - ((1 + ((nr * nrhs) * 2)) - 1)).max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((nrhs), (nr))),
                                )) as usize,
                            );
                            let (o2_, l2_, c2_) = (
                                ((1 + (nr * nrhs)) - 1).max(0) as usize,
                                (w6_ld) as usize,
                                (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                            );
                            let (s1_, s2_) =
                                crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                nr,
                                nrhs,
                                nr,
                                one,
                                &MatRef::new(&u.get_data()[o0_..], l0_, l0_, c0_),
                                ldu,
                                &MatRef::new(&*s1_, l1_, l1_, c1_),
                                nr,
                                zero,
                                &mut MatMut::new(s2_, l2_, l2_, c2_),
                                nr,
                            )?;
                        }
                    }
                    jreal = 0;
                    jimag = (nr * nrhs);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nr) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    jreal = (jreal + 1);
                                    jimag = (jimag + 1);
                                    bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nd, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ic = iwork[((inode + i) - 1)];
                    {
                        let w2_ =
                            swin(b, (ic - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldbx)))).max(1);
                        let mut w4_ = swin(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                        );
                        let w4_o = w4_.clone();
                        zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(ldbx));
                        sput_(
                            bx,
                            (ic - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                            nrhs,
                            ldbx,
                            &w4_,
                            &w4_o,
                        );
                    }
                    i += st_;
                }
            }
            j = i32::pow(2, (nlvl) as u32);
            sqre = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (nlvl, 1, -(1));
                lvl = lo_;
                while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                    lvl2 = ((2 * lvl) - 1);
                    if (lvl == 1) {
                        lf = 1;
                        ll = 1;
                    } else {
                        lf = i32::pow(2, (lvl - 1) as u32);
                        ll = ((2 * lf) - 1);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (lf, ll, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            im1 = (i - 1);
                            ic = iwork[(inode + im1)];
                            nl = iwork[(ndiml + im1)];
                            nr = iwork[(ndimr + im1)];
                            nlf = (ic - nl);
                            nrf = (ic + 1);
                            j = (j - 1);
                            {
                                let (w2_ld, w2_c) = (
                                    (ldbx).max(1),
                                    (((bx.len() as i32
                                        - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldbx).max(1)
                                        - 1)
                                        / (ldbx).max(1))
                                    .max(1),
                                );
                                let mut w2_ = mwin(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                );
                                let w2_o = w2_.clone();
                                let (w4_ld, w4_c) = (
                                    (ldb).max(1),
                                    (((b.len() as i32
                                        - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldb).max(1)
                                        - 1)
                                        / (ldb).max(1))
                                    .max(1),
                                );
                                let mut w4_ = mwin(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                );
                                let w4_o = w4_.clone();
                                let w6_ = vwin(
                                    perm,
                                    (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                    perm.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                );
                                let w8_ld = (ldgcol).max(1);
                                let w8_ = mwin(
                                    givcol,
                                    (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                    w8_ld,
                                    i32::min(
                                        ((givcol.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                            .max(1)
                                            + w8_ld
                                            - 1)
                                            / w8_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w10_ld = (ldu).max(1);
                                let w10_ = mwin(
                                    givnum,
                                    (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                    w10_ld,
                                    i32::min(
                                        ((givnum.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                            .max(1)
                                            + w10_ld
                                            - 1)
                                            / w10_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w12_ld = (ldu).max(1);
                                let w12_ = mwin(
                                    poles,
                                    (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                    w12_ld,
                                    i32::min(
                                        ((poles.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                            .max(1)
                                            + w12_ld
                                            - 1)
                                            / w12_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w14_ = vwin(
                                    difl,
                                    (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::min(
                                        difl.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w16_ld = (ldu).max(1);
                                let w16_ = mwin(
                                    difr,
                                    (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                    w16_ld,
                                    i32::min(
                                        ((difr.len() as i32
                                            - (nlf - 1
                                                + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                            .max(1)
                                            + w16_ld
                                            - 1)
                                            / w16_ld,
                                        i32::max(1, 2),
                                    ),
                                );
                                let w18_ = vwin(
                                    z,
                                    (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::min(
                                        z.len() as i32
                                            - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                        i32::max(1, (k[j])),
                                    ),
                                );
                                let w20_n = (((k[j]) * (1 + (nrhs))) + (2 * (nrhs))).max(1);
                                let mut w20_ = vwin(
                                    rwork,
                                    0,
                                    i32::min(
                                        w20_n,
                                        i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs)),
                                    ),
                                );
                                let w20_o = w20_.clone();
                                zlals0(
                                    icompq, nl, nr, sqre, nrhs, &mut w2_, ldbx, &mut w4_, ldb,
                                    &w6_, givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_,
                                    &w18_, k[j], c[j], s[j], &mut w20_,
                                )?;
                                info = 0;
                                mput_(
                                    bx,
                                    (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(w2_c, i32::max(1, (nrhs))),
                                    &w2_,
                                    &w2_o,
                                );
                                mput_(
                                    b,
                                    (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                    w4_ld,
                                    i32::min(w4_c, i32::max(1, (nrhs))),
                                    &w4_,
                                    &w4_o,
                                );
                                vput_(
                                    rwork,
                                    0,
                                    i32::min(
                                        w20_n,
                                        i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs)),
                                    ),
                                    &w20_,
                                    &w20_o,
                                );
                            }
                            i += st_;
                        }
                    }
                    lvl += st_;
                }
            }
            break 'l330;
        }

        j = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nlvl, 1);
            lvl = lo_;
            while (st_ > 0 && lvl <= hi_) || (st_ < 0 && lvl >= hi_) {
                lvl2 = ((2 * lvl) - 1);
                if (lvl == 1) {
                    lf = 1;
                    ll = 1;
                } else {
                    lf = i32::pow(2, (lvl - 1) as u32);
                    ll = ((2 * lf) - 1);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (ll, lf, -(1));
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        im1 = (i - 1);
                        ic = iwork[(inode + im1)];
                        nl = iwork[(ndiml + im1)];
                        nr = iwork[(ndimr + im1)];
                        nlf = (ic - nl);
                        nrf = (ic + 1);
                        if (i == ll) {
                            sqre = 0;
                        } else {
                            sqre = 1;
                        }
                        j = (j + 1);
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            let (w4_ld, w4_c) = (
                                (ldbx).max(1),
                                (((bx.len() as i32
                                    - (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldbx).max(1)
                                    - 1)
                                    / (ldbx).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                            );
                            let w4_o = w4_.clone();
                            let w6_ = vwin(
                                perm,
                                (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                                perm.len() as i32
                                    - (nlf - 1 + (lvl - 1) * (perm.get_shape()[0] as i32)),
                            );
                            let w8_ld = (ldgcol).max(1);
                            let w8_ = mwin(
                                givcol,
                                (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)),
                                w8_ld,
                                i32::min(
                                    ((givcol.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givcol.get_shape()[0] as i32)))
                                        .max(1)
                                        + w8_ld
                                        - 1)
                                        / w8_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w10_ld = (ldu).max(1);
                            let w10_ = mwin(
                                givnum,
                                (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)),
                                w10_ld,
                                i32::min(
                                    ((givnum.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (givnum.get_shape()[0] as i32)))
                                        .max(1)
                                        + w10_ld
                                        - 1)
                                        / w10_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w12_ld = (ldu).max(1);
                            let w12_ = mwin(
                                poles,
                                (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)),
                                w12_ld,
                                i32::min(
                                    ((poles.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (poles.get_shape()[0] as i32)))
                                        .max(1)
                                        + w12_ld
                                        - 1)
                                        / w12_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w14_ = vwin(
                                difl,
                                (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                i32::min(
                                    difl.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (difl.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w16_ld = (ldu).max(1);
                            let w16_ = mwin(
                                difr,
                                (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)),
                                w16_ld,
                                i32::min(
                                    ((difr.len() as i32
                                        - (nlf - 1 + (lvl2 - 1) * (difr.get_shape()[0] as i32)))
                                        .max(1)
                                        + w16_ld
                                        - 1)
                                        / w16_ld,
                                    i32::max(1, 2),
                                ),
                            );
                            let w18_ = vwin(
                                z,
                                (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                i32::min(
                                    z.len() as i32
                                        - (nlf - 1 + (lvl - 1) * (z.get_shape()[0] as i32)),
                                    i32::max(1, (k[j])),
                                ),
                            );
                            let w20_n = (((k[j]) * (1 + (nrhs))) + (2 * (nrhs))).max(1);
                            let mut w20_ = vwin(
                                rwork,
                                0,
                                i32::min(w20_n, i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs))),
                            );
                            let w20_o = w20_.clone();
                            zlals0(
                                icompq, nl, nr, sqre, nrhs, &mut w2_, ldb, &mut w4_, ldbx, &w6_,
                                givptr[j], &w8_, ldgcol, &w10_, ldu, &w12_, &w14_, &w16_, &w18_,
                                k[j], c[j], s[j], &mut w20_,
                            )?;
                            info = 0;
                            mput_(
                                b,
                                (nlf - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                            mput_(
                                bx,
                                (nlf - 1 + (1 - 1) * (bx.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (nrhs))),
                                &w4_,
                                &w4_o,
                            );
                            vput_(
                                rwork,
                                0,
                                i32::min(w20_n, i32::max(1, (k[j]) * (1 + (nrhs)) + 2 * (nrhs))),
                                &w20_,
                                &w20_o,
                            );
                        }
                        i += st_;
                    }
                }
                lvl += st_;
            }
        }
        ndb1 = ((nd + 1) / 2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ndb1, nd, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                i1 = (i - 1);
                ic = iwork[(inode + i1)];
                nl = iwork[(ndiml + i1)];
                nr = iwork[(ndimr + i1)];
                nlp1 = (nl + 1);
                if (i == nd) {
                    nrp1 = nr;
                } else {
                    nrp1 = (nr + 1);
                }
                nlf = (ic - nl);
                nrf = (ic + 1);
                j = ((nlp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nlp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).real_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nlp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nlp1).max(1),
                        (((rwork.len() as i32 - (1 - 1)).max(1) + (nlp1).max(1) - 1)
                            / (nlp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nlp1), (nlp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nlp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nlp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nlp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            (1 - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nlp1,
                            nrhs,
                            nlp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nlp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nlp1,
                        )?;
                    }
                }
                j = ((nlp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nlp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).imag_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nlp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nlp1).max(1),
                        (((rwork.len() as i32 - ((1 + (nlp1 * nrhs)) - 1)).max(1) + (nlp1).max(1)
                            - 1)
                            / (nlp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nlf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nlp1), (nlp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nlp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nlp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nlp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            ((1 + (nlp1 * nrhs)) - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nlp1,
                            nrhs,
                            nlp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nlp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nlp1,
                        )?;
                    }
                }
                jreal = 0;
                jimag = (nlp1 * nrhs);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nlf, ((nlf + nlp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                jimag = (jimag + 1);
                                bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                j = ((nrp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nrp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).real_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nrp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nrp1).max(1),
                        (((rwork.len() as i32 - (1 - 1)).max(1) + (nrp1).max(1) - 1)
                            / (nrp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nrp1), (nrp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nrp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nrp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nrp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            (1 - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nrp1,
                            nrhs,
                            nrp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nrp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nrp1,
                        )?;
                    }
                }
                j = ((nrp1 * nrhs) * 2);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nrp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                j = (j + 1);
                                rwork[j] = (b[(jrow, jcol)]).imag_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (ldu).max(1);

                    let w4_ld = (nrp1).max(1);

                    let (w6_ld, w6_c) = (
                        (nrp1).max(1),
                        (((rwork.len() as i32 - ((1 + (nrp1 * nrhs)) - 1)).max(1) + (nrp1).max(1)
                            - 1)
                            / (nrp1).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((vt.len() as i32
                                    - (nrf - 1 + (1 - 1) * (vt.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((nrp1), (nrp1))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            ((1 + ((nrp1 * nrhs) * 2)) - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((rwork.len() as i32 - ((1 + ((nrp1 * nrhs) * 2)) - 1)).max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((nrhs), (nrp1))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            ((1 + (nrp1 * nrhs)) - 1).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s1_, s2_) =
                            crate::helpers::win::split2_mut(rwork.get_data_mut(), o1_, o2_);
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nrp1,
                            nrhs,
                            nrp1,
                            one,
                            &MatRef::new(&vt.get_data()[o0_..], l0_, l0_, c0_),
                            ldu,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            nrp1,
                            zero,
                            &mut MatMut::new(s2_, l2_, l2_, c2_),
                            nrp1,
                        )?;
                    }
                }
                jreal = 0;
                jimag = (nrp1 * nrhs);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (nrf, ((nrf + nrp1) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                jimag = (jimag + 1);
                                bx[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                jrow += st_;
                            }
                        }
                        jcol += st_;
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

/// Real Single Precision implementation of `slalsd`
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
pub fn slalsd(
    uplo: Uplo,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
    ldb: i32,
    rcond: f32,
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
    let mut rank: i32 = 0;
    let mut bx: i32 = 0;
    let mut bxst: i32 = 0;
    let mut c: i32 = 0;
    let mut difl: i32 = 0;
    let mut difr: i32 = 0;
    let mut givcol: i32 = 0;
    let mut givnum: i32 = 0;
    let mut givptr: i32 = 0;
    let mut i: i32 = 0;
    let mut icmpq1: i32 = 0;
    let mut icmpq2: i32 = 0;
    let mut iwk: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nm1: i32 = 0;
    let mut nsize: i32 = 0;
    let mut nsub: i32 = 0;
    let mut nwork: i32 = 0;
    let mut perm: i32 = 0;
    let mut poles: i32 = 0;
    let mut s: i32 = 0;
    let mut sizei: i32 = 0;
    let mut smlszp: i32 = 0;
    let mut sqre: i32 = 0;
    let mut st: i32 = 0;
    let mut st1: i32 = 0;
    let mut u: i32 = 0;
    let mut vt: i32 = 0;
    let mut z: i32 = 0;
    let mut cs: f32 = zero;
    let mut eps: f32 = zero;
    let mut orgnrm: f32 = zero;
    let mut r_: f32 = zero;
    let mut rcnd: f32 = zero;
    let mut sn: f32 = zero;
    let mut tol: f32 = zero;
    info = 0;
    if (n < 0) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if ((ldb < 1) || (ldb < n)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    }
    eps = slamch(MachineParam::Eps);
    if ((rcond <= zero) || (rcond >= one)) {
        rcnd = eps;
    } else {
        rcnd = rcond;
    }
    rank = 0;
    if (n == 0) {
        {
            return Ok((rank, info));
        }
    } else if (n == 1) {
        if (d[1_i32] == zero) {
            {
                slaset(None, 1, nrhs, zero, zero, b, ldb);
            }
        } else {
            rank = 1;
            {
                slascl(MatrixType::General, 0, 0, d[1_i32], one, 1, nrhs, b, ldb)?;
                info = 0;
            }
            d[1_i32] = (d[1_i32]).abs();
        }
        {
            return Ok((rank, info));
        }
    }
    if (uplo == Uplo::Lower) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    slartg(d[i], e[i], &mut cs, &mut sn, &mut r_);
                }
                d[i] = r_;
                e[i] = (sn * d[(i + 1)]);
                d[(i + 1)] = (cs * d[(i + 1)]);
                if (nrhs == 1) {
                    {
                        let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        srot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                        vput_(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                } else {
                    work[((i * 2) - 1)] = cs;
                    work[(i * 2)] = sn;
                }
                i += st_;
            }
        }
        if (nrhs > 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            cs = work[((j * 2) - 1)];
                            sn = work[(j * 2)];
                            {
                                let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                srot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                                vput_(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            j += st_;
                        }
                    }
                    i += st_;
                }
            }
        }
    }
    nm1 = (n - 1);
    orgnrm = {
        let r_ = slanst(Norm::Max, n, d, e);
        r_
    };
    if (orgnrm == zero) {
        {
            slaset(None, n, nrhs, zero, zero, b, ldb);
        }
        {
            return Ok((rank, info));
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            slascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        let (w2_ld, w2_c) = (
            (nm1).max(1),
            (((e.len() as i32 - 0).max(1) + (nm1).max(1) - 1) / (nm1).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            slascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                nm1,
                1,
                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                nm1,
            )?;
        }
        info = 0;
    }
    if (n <= smlsiz) {
        nwork = (1 + (n * n));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let a0_ = (0).max(0) as usize;
                slaset(
                    None,
                    n,
                    n,
                    zero,
                    one,
                    &mut MatMut::new(
                        &mut work.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                );
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let (w4_ld, w4_c) = (
                (n).max(1),
                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let w6_n = (4 * (n)).max(1);
            let mut w6_ = vwin(work, (nwork - 1), i32::min(w6_n, i32::max(1, 4 * (n))));
            let w6_o = w6_.clone();
            let r_ = {
                let a0_ = (0).max(0) as usize;
                let a1_ = (0).max(0) as usize;
                let mut du_ = [Default::default(); 1];
                slasdq(
                    Uplo::Upper,
                    0,
                    n,
                    n,
                    0,
                    nrhs,
                    d,
                    e,
                    &mut MatMut::new(
                        &mut work.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                    &mut MatMut::new(&mut du_, 1, 1, 1),
                    n,
                    b,
                    ldb,
                    &mut w6_,
                )?
            };
            info = r_;
            vput_(
                work,
                (nwork - 1),
                i32::min(w6_n, i32::max(1, 4 * (n))),
                &w6_,
                &w6_o,
            );
        }
        if (info != 0) {
            {
                return Ok((rank, info));
            }
        }
        tol = (rcnd
            * (d[{
                let r_ = isamax(n, d, 1);
                r_
            }])
            .abs());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (d[i] <= tol) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            slaset(
                                None,
                                1,
                                nrhs,
                                zero,
                                zero,
                                &mut MatMut::new(
                                    &mut b.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldb,
                            );
                        }
                    }
                } else {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                d[i],
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    rank = (rank + 1);
                }
                i += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                work,
                0,
                w2_ld,
                i32::min(
                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let (w4_ld, w4_c) = (
                (n).max(1),
                (((work.len() as i32 - (nwork - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w4_ = mwin(
                work,
                (nwork - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
            );
            let w4_o = w4_.clone();
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                b,
                ldb,
                zero,
                &mut w4_,
                n,
            )?;
            mput_(
                work,
                (nwork - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
                &w4_,
                &w4_o,
            );
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                work,
                (nwork - 1),
                w2_ld,
                i32::min(
                    ((work.len() as i32 - (nwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (nrhs)),
                ),
            );
            slacpy(None, n, nrhs, &w2_, n, b, ldb);
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (0).max(0) as usize,
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    orgnrm,
                    n,
                    1,
                    &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                )?;
            }
            info = 0;
        }
        {
            slasrt(SortOrder::Decreasing, n, d)?;
            info = 0;
        }
        {
            slascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
            info = 0;
        }
        {
            return Ok((rank, info));
        }
    }
    nlvl = (toi(((fr(n) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1);
    smlszp = (smlsiz + 1);
    u = 1;
    vt = (1 + (smlsiz * n));
    difl = (vt + (smlszp * n));
    difr = (difl + (nlvl * n));
    z = (difr + ((nlvl * n) * 2));
    c = (z + (nlvl * n));
    s = (c + n);
    poles = (s + n);
    givnum = (poles + ((2 * nlvl) * n));
    bx = (givnum + ((2 * nlvl) * n));
    nwork = (bx + (n * nrhs));
    sizei = (1 + n);
    k = (sizei + n);
    givptr = (k + n);
    perm = (givptr + n);
    givcol = (perm + (nlvl * n));
    iwk = (givcol + ((nlvl * n) * 2));
    st = 1;
    sqre = 0;
    icmpq1 = 1;
    icmpq2 = 0;
    nsub = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() < eps) {
                d[i] = fsign(eps, d[i]);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nm1, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (((e[i]).abs() < eps) || (i == nm1)) {
                nsub = (nsub + 1);
                iwork[nsub] = st;
                if (i < nm1) {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else if ((e[i]).abs() >= eps) {
                    nsize = ((n - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                    nsub = (nsub + 1);
                    iwork[nsub] = n;
                    iwork[((sizei + nsub) - 1)] = 1;
                    {
                        let w2_ = swin(b, (n - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + nm1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + nm1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                }
                st1 = (st - 1);
                if (nsize == 1) {
                    {
                        let w2_ =
                            swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + st1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        scopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + st1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                } else if (nsize <= smlsiz) {
                    {
                        let (w2_ld, w2_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = ((vt + st1) - 1).max(0) as usize;
                            slaset(
                                None,
                                nsize,
                                nsize,
                                zero,
                                one,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = ((nsize) - 1).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((work.len() as i32 - (nwork - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w10_ld, w10_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        let w12_n = (4 * (nsize)).max(1);
                        let mut w12_ =
                            vwin(work, (nwork - 1), i32::min(w12_n, i32::max(1, 4 * (nsize))));
                        let w12_o = w12_.clone();
                        let r_ = {
                            let a0_ = ((vt + st1) - 1).max(0) as usize;
                            let a1_ =
                                (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let mut du_ = [Default::default(); 1];
                            slasdq(
                                Uplo::Upper,
                                0,
                                nsize,
                                nsize,
                                0,
                                nrhs,
                                &mut w2_,
                                &mut w4_,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a0_..],
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                                &mut MatMut::new(&mut du_, 1, 1, 1),
                                n,
                                &mut MatMut::new(
                                    &mut b.get_data_mut()[a1_..],
                                    (w10_ld) as usize,
                                    (w10_ld) as usize,
                                    (i32::min(w10_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldb,
                                &mut w12_,
                            )?
                        };
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            work,
                            (nwork - 1),
                            i32::min(w12_n, i32::max(1, 4 * (nsize))),
                            &w12_,
                            &w12_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    {
                        let w2_ld = (ldb).max(1);

                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((bx + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ = ((bx + st1) - 1).max(0) as usize;
                            slacpy(
                                None,
                                nsize,
                                nrhs,
                                &MatRef::new(
                                    &b.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (nrhs)),
                                    )) as usize,
                                ),
                                ldb,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                } else {
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (st - 1)).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            work,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                        );
                        let w6_o = w6_.clone();
                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w8_ = mwin(
                            work,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                        );
                        let w8_o = w8_.clone();
                        let w10_n = (nsize).max(1);
                        let mut w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                        );
                        let w10_o = w10_.clone();
                        let (w12_ld, w12_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((difl + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w12_ = mwin(work, ((difl + st1) - 1), w12_ld, w12_c);
                        let w12_o = w12_.clone();
                        let (w14_ld, w14_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((difr + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w14_ = mwin(
                            work,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w14_o = w14_.clone();
                        let (w16_ld, w16_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((z + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w16_ = mwin(
                            work,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                        );
                        let w16_o = w16_.clone();
                        let (w18_ld, w18_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((poles + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w18_ = mwin(
                            work,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w18_o = w18_.clone();
                        let w20_n = (nsize).max(1);
                        let mut w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                        );
                        let w20_o = w20_.clone();
                        let (w22_ld, w22_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w22_o = w22_.clone();
                        let (w24_ld, w24_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                        );
                        let w24_o = w24_.clone();
                        let (w26_ld, w26_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((givnum + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w26_ = mwin(
                            work,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w26_o = w26_.clone();
                        let w28_n = (nsize).max(1);
                        let mut w28_ =
                            vwin(work, ((c + st1) - 1), i32::min(w28_n, i32::max(1, (nsize))));
                        let w28_o = w28_.clone();
                        let w30_n = (nsize).max(1);
                        let mut w30_ =
                            vwin(work, ((s + st1) - 1), i32::min(w30_n, i32::max(1, (nsize))));
                        let w30_o = w30_.clone();
                        let w32_n = ((6 * (nsize)) + (((smlsiz) + 1) * ((smlsiz) + 1))).max(1);
                        let mut w32_ = vwin(
                            work,
                            (nwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                        );
                        let w32_o = w32_.clone();
                        let w34_n = (7 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 7 * (nsize))));
                        let w34_o = w34_.clone();
                        let r_ = slasda(
                            icmpq1, smlsiz, nsize, sqre, &mut w2_, &mut w4_, &mut w6_, n, &mut w8_,
                            &mut w10_, &mut w12_, &mut w14_, &mut w16_, &mut w18_, &mut w20_,
                            &mut w22_, n, &mut w24_, &mut w26_, &mut w28_, &mut w30_, &mut w32_,
                            &mut w34_,
                        )?;
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        mput_(
                            work,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                            &w6_,
                            &w6_o,
                        );
                        mput_(
                            work,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                            &w8_,
                            &w8_o,
                        );
                        vput_(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                            &w10_,
                            &w10_o,
                        );
                        mput_(work, ((difl + st1) - 1), w12_ld, w12_c, &w12_, &w12_o);
                        mput_(
                            work,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                            &w14_,
                            &w14_o,
                        );
                        mput_(
                            work,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                            &w16_,
                            &w16_o,
                        );
                        mput_(
                            work,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                            &w18_,
                            &w18_o,
                        );
                        vput_(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                            &w20_,
                            &w20_o,
                        );
                        mput_(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                            &w22_,
                            &w22_o,
                        );
                        mput_(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                            &w24_,
                            &w24_o,
                        );
                        mput_(
                            work,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                            &w26_,
                            &w26_o,
                        );
                        vput_(
                            work,
                            ((c + st1) - 1),
                            i32::min(w28_n, i32::max(1, (nsize))),
                            &w28_,
                            &w28_o,
                        );
                        vput_(
                            work,
                            ((s + st1) - 1),
                            i32::min(w30_n, i32::max(1, (nsize))),
                            &w30_,
                            &w30_o,
                        );
                        vput_(
                            work,
                            (nwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                            &w32_,
                            &w32_o,
                        );
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 7 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    bxst = (bx + st1);
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                        );
                        let w2_o = w2_.clone();
                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w4_ =
                            mwin(work, (bxst - 1), w4_ld, i32::min(w4_c, i32::max(1, (nrhs))));
                        let w4_o = w4_.clone();
                        let w6_ld = (n).max(1);
                        let w6_ = mwin(
                            work,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(
                                ((work.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                                i32::max(1, (smlsiz)),
                            ),
                        );
                        let w8_ld = (n).max(1);
                        let w8_ = mwin(
                            work,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(
                                ((work.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1) / w8_ld,
                                i32::max(1, (smlsiz) + 1),
                            ),
                        );
                        let w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w12_ld = (n).max(1);
                        let w12_ = mwin(
                            work,
                            ((difl + st1) - 1),
                            w12_ld,
                            i32::min(
                                ((work.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1)
                                    / w12_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w14_ld = (n).max(1);
                        let w14_ = mwin(
                            work,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(
                                ((work.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1)
                                    / w14_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w16_ld = (n).max(1);
                        let w16_ = mwin(
                            work,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(
                                ((work.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1)
                                    / w16_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w18_ld = (n).max(1);
                        let w18_ = mwin(
                            work,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(
                                ((work.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                    / w18_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(
                                iwork.len() as i32 - ((givptr + st1) - 1),
                                i32::max(1, (nsize)),
                            ),
                        );
                        let w22_ld = (n).max(1);
                        let w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                    / w22_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w24_ld = (n).max(1);
                        let w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                    / w24_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w26_ld = (n).max(1);
                        let w26_ = mwin(
                            work,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(
                                ((work.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                    / w26_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w28_ = vwin(
                            work,
                            ((c + st1) - 1),
                            i32::min(work.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w30_ = vwin(
                            work,
                            ((s + st1) - 1),
                            i32::min(work.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w32_n = (nsize).max(1);
                        let mut w32_ =
                            vwin(work, (nwork - 1), i32::min(w32_n, i32::max(1, (nsize))));
                        let w32_o = w32_.clone();
                        let w34_n = (3 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                        let w34_o = w34_.clone();
                        slalsa(
                            icmpq2, smlsiz, nsize, nrhs, &mut w2_, ldb, &mut w4_, n, &w6_, n, &w8_,
                            &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_,
                            &w28_, &w30_, &mut w32_, &mut w34_,
                        )?;
                        info = 0;
                        mput_(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                            &w2_,
                            &w2_o,
                        );
                        mput_(
                            work,
                            (bxst - 1),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (nrhs))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            (nwork - 1),
                            i32::min(w32_n, i32::max(1, (nsize))),
                            &w32_,
                            &w32_o,
                        );
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 3 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                }
                st = (i + 1);
            }
            i += st_;
        }
    }
    tol = (rcnd
        * (d[{
            let r_ = isamax(n, d, 1);
            r_
        }])
        .abs());
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() <= tol) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (((bx + i) - 1) - 1).max(0) as usize;
                        slaset(
                            None,
                            1,
                            nrhs,
                            zero,
                            zero,
                            &mut MatMut::new(
                                &mut work.get_data_mut()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            n,
                        );
                    }
                }
            } else {
                rank = (rank + 1);
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((bx + i) - 1) - 1).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                        );
                        slascl(
                            MatrixType::General,
                            0,
                            0,
                            d[i],
                            one,
                            1,
                            nrhs,
                            &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        )?;
                    }
                    info = 0;
                }
            }
            d[i] = (d[i]).abs();
            i += st_;
        }
    }
    icmpq2 = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsub, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            st = iwork[i];
            st1 = (st - 1);
            nsize = iwork[((sizei + i) - 1)];
            bxst = (bx + st1);
            if (nsize == 1) {
                {
                    let w2_ = swin(work, (bxst - 1), nrhs, n);
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ =
                        swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                    let w4_o = w4_.clone();
                    scopy(nrhs, &w2_, i32::signum(n), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
            } else if (nsize <= smlsiz) {
                {
                    let w2_ld = (n).max(1);

                    let w4_ld = (n).max(1);

                    let (w6_ld, w6_c) = (
                        (ldb).max(1),
                        (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                            .max(1)
                            + (ldb).max(1)
                            - 1)
                            / (ldb).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((vt + st1) - 1).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((work.len() as i32 - ((vt + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                                i32::max(1, i32::max((nsize), (nsize))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (bxst - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((work.len() as i32 - (bxst - 1)).max(1) + w4_ld - 1) / w4_ld,
                                i32::max(1, i32::max((nrhs), (nsize))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s0_, s1_) =
                            crate::helpers::win::split2_mut(work.get_data_mut(), o0_, o1_);
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nsize,
                            nrhs,
                            nsize,
                            one,
                            &MatRef::new(&*s0_, l0_, l0_, c0_),
                            n,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            n,
                            zero,
                            &mut MatMut::new(&mut b.get_data_mut()[o2_..], l2_, l2_, c2_),
                            ldb,
                        )?;
                    }
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ =
                        mwin(work, (bxst - 1), w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                            .max(1)
                            + (ldb).max(1)
                            - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (n).max(1);
                    let w6_ = mwin(
                        work,
                        ((u + st1) - 1),
                        w6_ld,
                        i32::min(
                            ((work.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                            i32::max(1, (smlsiz)),
                        ),
                    );
                    let w8_ld = (n).max(1);
                    let w8_ = mwin(
                        work,
                        ((vt + st1) - 1),
                        w8_ld,
                        i32::min(
                            ((work.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1) / w8_ld,
                            i32::max(1, (smlsiz) + 1),
                        ),
                    );
                    let w10_ = vwin(
                        iwork,
                        ((k + st1) - 1),
                        i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w12_ld = (n).max(1);
                    let w12_ = mwin(
                        work,
                        ((difl + st1) - 1),
                        w12_ld,
                        i32::min(
                            ((work.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1) / w12_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w14_ld = (n).max(1);
                    let w14_ = mwin(
                        work,
                        ((difr + st1) - 1),
                        w14_ld,
                        i32::min(
                            ((work.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1) / w14_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w16_ld = (n).max(1);
                    let w16_ = mwin(
                        work,
                        ((z + st1) - 1),
                        w16_ld,
                        i32::min(
                            ((work.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1) / w16_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w18_ld = (n).max(1);
                    let w18_ = mwin(
                        work,
                        ((poles + st1) - 1),
                        w18_ld,
                        i32::min(
                            ((work.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                / w18_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w20_ = vwin(
                        iwork,
                        ((givptr + st1) - 1),
                        i32::min(
                            iwork.len() as i32 - ((givptr + st1) - 1),
                            i32::max(1, (nsize)),
                        ),
                    );
                    let w22_ld = (n).max(1);
                    let w22_ = mwin(
                        iwork,
                        ((givcol + st1) - 1),
                        w22_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                / w22_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w24_ld = (n).max(1);
                    let w24_ = mwin(
                        iwork,
                        ((perm + st1) - 1),
                        w24_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                / w24_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w26_ld = (n).max(1);
                    let w26_ = mwin(
                        work,
                        ((givnum + st1) - 1),
                        w26_ld,
                        i32::min(
                            ((work.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                / w26_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w28_ = vwin(
                        work,
                        ((c + st1) - 1),
                        i32::min(work.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w30_ = vwin(
                        work,
                        ((s + st1) - 1),
                        i32::min(work.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w32_n = (nsize).max(1);
                    let mut w32_ = vwin(work, (nwork - 1), i32::min(w32_n, i32::max(1, (nsize))));
                    let w32_o = w32_.clone();
                    let w34_n = (3 * (nsize)).max(1);
                    let mut w34_ =
                        vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                    let w34_o = w34_.clone();
                    slalsa(
                        icmpq2, smlsiz, nsize, nrhs, &mut w2_, n, &mut w4_, ldb, &w6_, n, &w8_,
                        &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_, &w28_,
                        &w30_, &mut w32_, &mut w34_,
                    )?;
                    info = 0;
                    mput_(
                        work,
                        (bxst - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                    mput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (nwork - 1),
                        i32::min(w32_n, i32::max(1, (nsize))),
                        &w32_,
                        &w32_o,
                    );
                    vput_(
                        iwork,
                        (iwk - 1),
                        i32::min(w34_n, i32::max(1, 3 * (nsize))),
                        &w34_,
                        &w34_o,
                    );
                }
                if (info != 0) {
                    {
                        return Ok((rank, info));
                    }
                }
            }
            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            slascl(
                MatrixType::General,
                0,
                0,
                one,
                orgnrm,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        slasrt(SortOrder::Decreasing, n, d)?;
        info = 0;
    }
    {
        slascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
        info = 0;
    }
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Real Double Precision implementation of `dlalsd`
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
pub fn dlalsd(
    uplo: Uplo,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
    ldb: i32,
    rcond: f64,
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
    let mut rank: i32 = 0;
    let mut bx: i32 = 0;
    let mut bxst: i32 = 0;
    let mut c: i32 = 0;
    let mut difl: i32 = 0;
    let mut difr: i32 = 0;
    let mut givcol: i32 = 0;
    let mut givnum: i32 = 0;
    let mut givptr: i32 = 0;
    let mut i: i32 = 0;
    let mut icmpq1: i32 = 0;
    let mut icmpq2: i32 = 0;
    let mut iwk: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nm1: i32 = 0;
    let mut nsize: i32 = 0;
    let mut nsub: i32 = 0;
    let mut nwork: i32 = 0;
    let mut perm: i32 = 0;
    let mut poles: i32 = 0;
    let mut s: i32 = 0;
    let mut sizei: i32 = 0;
    let mut smlszp: i32 = 0;
    let mut sqre: i32 = 0;
    let mut st: i32 = 0;
    let mut st1: i32 = 0;
    let mut u: i32 = 0;
    let mut vt: i32 = 0;
    let mut z: i32 = 0;
    let mut cs: f64 = zero;
    let mut eps: f64 = zero;
    let mut orgnrm: f64 = zero;
    let mut r_: f64 = zero;
    let mut rcnd: f64 = zero;
    let mut sn: f64 = zero;
    let mut tol: f64 = zero;
    info = 0;
    if (n < 0) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if ((ldb < 1) || (ldb < n)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    }
    eps = dlamch(MachineParam::Eps);
    if ((rcond <= zero) || (rcond >= one)) {
        rcnd = eps;
    } else {
        rcnd = rcond;
    }
    rank = 0;
    if (n == 0) {
        {
            return Ok((rank, info));
        }
    } else if (n == 1) {
        if (d[1_i32] == zero) {
            {
                dlaset(None, 1, nrhs, zero, zero, b, ldb);
            }
        } else {
            rank = 1;
            {
                dlascl(MatrixType::General, 0, 0, d[1_i32], one, 1, nrhs, b, ldb)?;
                info = 0;
            }
            d[1_i32] = (d[1_i32]).abs();
        }
        {
            return Ok((rank, info));
        }
    }
    if (uplo == Uplo::Lower) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    dlartg(d[i], e[i], &mut cs, &mut sn, &mut r_);
                }
                d[i] = r_;
                e[i] = (sn * d[(i + 1)]);
                d[(i + 1)] = (cs * d[(i + 1)]);
                if (nrhs == 1) {
                    {
                        let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        drot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                        vput_(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                } else {
                    work[((i * 2) - 1)] = cs;
                    work[(i * 2)] = sn;
                }
                i += st_;
            }
        }
        if (nrhs > 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            cs = work[((j * 2) - 1)];
                            sn = work[(j * 2)];
                            {
                                let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                drot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                                vput_(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            j += st_;
                        }
                    }
                    i += st_;
                }
            }
        }
    }
    nm1 = (n - 1);
    orgnrm = {
        let r_ = dlanst(Norm::Max, n, d, e);
        r_
    };
    if (orgnrm == zero) {
        {
            dlaset(None, n, nrhs, zero, zero, b, ldb);
        }
        {
            return Ok((rank, info));
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            dlascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        let (w2_ld, w2_c) = (
            (nm1).max(1),
            (((e.len() as i32 - 0).max(1) + (nm1).max(1) - 1) / (nm1).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            dlascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                nm1,
                1,
                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                nm1,
            )?;
        }
        info = 0;
    }
    if (n <= smlsiz) {
        nwork = (1 + (n * n));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let a0_ = (0).max(0) as usize;
                dlaset(
                    None,
                    n,
                    n,
                    zero,
                    one,
                    &mut MatMut::new(
                        &mut work.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                );
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let (w4_ld, w4_c) = (
                (n).max(1),
                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let w6_n = (4 * (n)).max(1);
            let mut w6_ = vwin(work, (nwork - 1), i32::min(w6_n, i32::max(1, 4 * (n))));
            let w6_o = w6_.clone();
            let r_ = {
                let a0_ = (0).max(0) as usize;
                let a1_ = (0).max(0) as usize;
                let mut du_ = [Default::default(); 1];
                dlasdq(
                    Uplo::Upper,
                    0,
                    n,
                    n,
                    0,
                    nrhs,
                    d,
                    e,
                    &mut MatMut::new(
                        &mut work.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                    &mut MatMut::new(&mut du_, 1, 1, 1),
                    n,
                    b,
                    ldb,
                    &mut w6_,
                )?
            };
            info = r_;
            vput_(
                work,
                (nwork - 1),
                i32::min(w6_n, i32::max(1, 4 * (n))),
                &w6_,
                &w6_o,
            );
        }
        if (info != 0) {
            {
                return Ok((rank, info));
            }
        }
        tol = (rcnd
            * (d[{
                let r_ = idamax(n, d, 1);
                r_
            }])
            .abs());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (d[i] <= tol) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            dlaset(
                                None,
                                1,
                                nrhs,
                                zero,
                                zero,
                                &mut MatMut::new(
                                    &mut b.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldb,
                            );
                        }
                    }
                } else {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                d[i],
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    rank = (rank + 1);
                }
                i += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                work,
                0,
                w2_ld,
                i32::min(
                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let (w4_ld, w4_c) = (
                (n).max(1),
                (((work.len() as i32 - (nwork - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w4_ = mwin(
                work,
                (nwork - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
            );
            let w4_o = w4_.clone();
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                b,
                ldb,
                zero,
                &mut w4_,
                n,
            )?;
            mput_(
                work,
                (nwork - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
                &w4_,
                &w4_o,
            );
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                work,
                (nwork - 1),
                w2_ld,
                i32::min(
                    ((work.len() as i32 - (nwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (nrhs)),
                ),
            );
            dlacpy(None, n, nrhs, &w2_, n, b, ldb);
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (0).max(0) as usize,
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    orgnrm,
                    n,
                    1,
                    &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                )?;
            }
            info = 0;
        }
        {
            dlasrt(SortOrder::Decreasing, n, d)?;
            info = 0;
        }
        {
            dlascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
            info = 0;
        }
        {
            return Ok((rank, info));
        }
    }
    nlvl = (toi(((fr(n) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1);
    smlszp = (smlsiz + 1);
    u = 1;
    vt = (1 + (smlsiz * n));
    difl = (vt + (smlszp * n));
    difr = (difl + (nlvl * n));
    z = (difr + ((nlvl * n) * 2));
    c = (z + (nlvl * n));
    s = (c + n);
    poles = (s + n);
    givnum = (poles + ((2 * nlvl) * n));
    bx = (givnum + ((2 * nlvl) * n));
    nwork = (bx + (n * nrhs));
    sizei = (1 + n);
    k = (sizei + n);
    givptr = (k + n);
    perm = (givptr + n);
    givcol = (perm + (nlvl * n));
    iwk = (givcol + ((nlvl * n) * 2));
    st = 1;
    sqre = 0;
    icmpq1 = 1;
    icmpq2 = 0;
    nsub = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() < eps) {
                d[i] = fsign(eps, d[i]);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nm1, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (((e[i]).abs() < eps) || (i == nm1)) {
                nsub = (nsub + 1);
                iwork[nsub] = st;
                if (i < nm1) {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else if ((e[i]).abs() >= eps) {
                    nsize = ((n - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                    nsub = (nsub + 1);
                    iwork[nsub] = n;
                    iwork[((sizei + nsub) - 1)] = 1;
                    {
                        let w2_ = swin(b, (n - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + nm1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + nm1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                }
                st1 = (st - 1);
                if (nsize == 1) {
                    {
                        let w2_ =
                            swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + st1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        dcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + st1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                } else if (nsize <= smlsiz) {
                    {
                        let (w2_ld, w2_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = ((vt + st1) - 1).max(0) as usize;
                            dlaset(
                                None,
                                nsize,
                                nsize,
                                zero,
                                one,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = ((nsize) - 1).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((work.len() as i32 - (nwork - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w10_ld, w10_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        let w12_n = (4 * (nsize)).max(1);
                        let mut w12_ =
                            vwin(work, (nwork - 1), i32::min(w12_n, i32::max(1, 4 * (nsize))));
                        let w12_o = w12_.clone();
                        let r_ = {
                            let a0_ = ((vt + st1) - 1).max(0) as usize;
                            let a1_ =
                                (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let mut du_ = [Default::default(); 1];
                            dlasdq(
                                Uplo::Upper,
                                0,
                                nsize,
                                nsize,
                                0,
                                nrhs,
                                &mut w2_,
                                &mut w4_,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a0_..],
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                                &mut MatMut::new(&mut du_, 1, 1, 1),
                                n,
                                &mut MatMut::new(
                                    &mut b.get_data_mut()[a1_..],
                                    (w10_ld) as usize,
                                    (w10_ld) as usize,
                                    (i32::min(w10_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldb,
                                &mut w12_,
                            )?
                        };
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            work,
                            (nwork - 1),
                            i32::min(w12_n, i32::max(1, 4 * (nsize))),
                            &w12_,
                            &w12_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    {
                        let w2_ld = (ldb).max(1);

                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((bx + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ = ((bx + st1) - 1).max(0) as usize;
                            dlacpy(
                                None,
                                nsize,
                                nrhs,
                                &MatRef::new(
                                    &b.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (nrhs)),
                                    )) as usize,
                                ),
                                ldb,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                } else {
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (st - 1)).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            work,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                        );
                        let w6_o = w6_.clone();
                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w8_ = mwin(
                            work,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                        );
                        let w8_o = w8_.clone();
                        let w10_n = (nsize).max(1);
                        let mut w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                        );
                        let w10_o = w10_.clone();
                        let (w12_ld, w12_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((difl + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w12_ = mwin(work, ((difl + st1) - 1), w12_ld, w12_c);
                        let w12_o = w12_.clone();
                        let (w14_ld, w14_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((difr + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w14_ = mwin(
                            work,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w14_o = w14_.clone();
                        let (w16_ld, w16_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((z + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w16_ = mwin(
                            work,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                        );
                        let w16_o = w16_.clone();
                        let (w18_ld, w18_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((poles + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w18_ = mwin(
                            work,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w18_o = w18_.clone();
                        let w20_n = (nsize).max(1);
                        let mut w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                        );
                        let w20_o = w20_.clone();
                        let (w22_ld, w22_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w22_o = w22_.clone();
                        let (w24_ld, w24_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                        );
                        let w24_o = w24_.clone();
                        let (w26_ld, w26_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((givnum + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w26_ = mwin(
                            work,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w26_o = w26_.clone();
                        let w28_n = (nsize).max(1);
                        let mut w28_ =
                            vwin(work, ((c + st1) - 1), i32::min(w28_n, i32::max(1, (nsize))));
                        let w28_o = w28_.clone();
                        let w30_n = (nsize).max(1);
                        let mut w30_ =
                            vwin(work, ((s + st1) - 1), i32::min(w30_n, i32::max(1, (nsize))));
                        let w30_o = w30_.clone();
                        let w32_n = ((6 * (nsize)) + (((smlsiz) + 1) * ((smlsiz) + 1))).max(1);
                        let mut w32_ = vwin(
                            work,
                            (nwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                        );
                        let w32_o = w32_.clone();
                        let w34_n = (7 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 7 * (nsize))));
                        let w34_o = w34_.clone();
                        let r_ = dlasda(
                            icmpq1, smlsiz, nsize, sqre, &mut w2_, &mut w4_, &mut w6_, n, &mut w8_,
                            &mut w10_, &mut w12_, &mut w14_, &mut w16_, &mut w18_, &mut w20_,
                            &mut w22_, n, &mut w24_, &mut w26_, &mut w28_, &mut w30_, &mut w32_,
                            &mut w34_,
                        )?;
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        mput_(
                            work,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                            &w6_,
                            &w6_o,
                        );
                        mput_(
                            work,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                            &w8_,
                            &w8_o,
                        );
                        vput_(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                            &w10_,
                            &w10_o,
                        );
                        mput_(work, ((difl + st1) - 1), w12_ld, w12_c, &w12_, &w12_o);
                        mput_(
                            work,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                            &w14_,
                            &w14_o,
                        );
                        mput_(
                            work,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                            &w16_,
                            &w16_o,
                        );
                        mput_(
                            work,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                            &w18_,
                            &w18_o,
                        );
                        vput_(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                            &w20_,
                            &w20_o,
                        );
                        mput_(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                            &w22_,
                            &w22_o,
                        );
                        mput_(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                            &w24_,
                            &w24_o,
                        );
                        mput_(
                            work,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                            &w26_,
                            &w26_o,
                        );
                        vput_(
                            work,
                            ((c + st1) - 1),
                            i32::min(w28_n, i32::max(1, (nsize))),
                            &w28_,
                            &w28_o,
                        );
                        vput_(
                            work,
                            ((s + st1) - 1),
                            i32::min(w30_n, i32::max(1, (nsize))),
                            &w30_,
                            &w30_o,
                        );
                        vput_(
                            work,
                            (nwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                            &w32_,
                            &w32_o,
                        );
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 7 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    bxst = (bx + st1);
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                        );
                        let w2_o = w2_.clone();
                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w4_ =
                            mwin(work, (bxst - 1), w4_ld, i32::min(w4_c, i32::max(1, (nrhs))));
                        let w4_o = w4_.clone();
                        let w6_ld = (n).max(1);
                        let w6_ = mwin(
                            work,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(
                                ((work.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                                i32::max(1, (smlsiz)),
                            ),
                        );
                        let w8_ld = (n).max(1);
                        let w8_ = mwin(
                            work,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(
                                ((work.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1) / w8_ld,
                                i32::max(1, (smlsiz) + 1),
                            ),
                        );
                        let w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w12_ld = (n).max(1);
                        let w12_ = mwin(
                            work,
                            ((difl + st1) - 1),
                            w12_ld,
                            i32::min(
                                ((work.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1)
                                    / w12_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w14_ld = (n).max(1);
                        let w14_ = mwin(
                            work,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(
                                ((work.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1)
                                    / w14_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w16_ld = (n).max(1);
                        let w16_ = mwin(
                            work,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(
                                ((work.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1)
                                    / w16_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w18_ld = (n).max(1);
                        let w18_ = mwin(
                            work,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(
                                ((work.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                    / w18_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(
                                iwork.len() as i32 - ((givptr + st1) - 1),
                                i32::max(1, (nsize)),
                            ),
                        );
                        let w22_ld = (n).max(1);
                        let w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                    / w22_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w24_ld = (n).max(1);
                        let w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                    / w24_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w26_ld = (n).max(1);
                        let w26_ = mwin(
                            work,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(
                                ((work.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                    / w26_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w28_ = vwin(
                            work,
                            ((c + st1) - 1),
                            i32::min(work.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w30_ = vwin(
                            work,
                            ((s + st1) - 1),
                            i32::min(work.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w32_n = (nsize).max(1);
                        let mut w32_ =
                            vwin(work, (nwork - 1), i32::min(w32_n, i32::max(1, (nsize))));
                        let w32_o = w32_.clone();
                        let w34_n = (3 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                        let w34_o = w34_.clone();
                        dlalsa(
                            icmpq2, smlsiz, nsize, nrhs, &mut w2_, ldb, &mut w4_, n, &w6_, n, &w8_,
                            &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_,
                            &w28_, &w30_, &mut w32_, &mut w34_,
                        )?;
                        info = 0;
                        mput_(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                            &w2_,
                            &w2_o,
                        );
                        mput_(
                            work,
                            (bxst - 1),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (nrhs))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            (nwork - 1),
                            i32::min(w32_n, i32::max(1, (nsize))),
                            &w32_,
                            &w32_o,
                        );
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 3 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                }
                st = (i + 1);
            }
            i += st_;
        }
    }
    tol = (rcnd
        * (d[{
            let r_ = idamax(n, d, 1);
            r_
        }])
        .abs());
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() <= tol) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (((bx + i) - 1) - 1).max(0) as usize;
                        dlaset(
                            None,
                            1,
                            nrhs,
                            zero,
                            zero,
                            &mut MatMut::new(
                                &mut work.get_data_mut()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            n,
                        );
                    }
                }
            } else {
                rank = (rank + 1);
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((bx + i) - 1) - 1).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                        );
                        dlascl(
                            MatrixType::General,
                            0,
                            0,
                            d[i],
                            one,
                            1,
                            nrhs,
                            &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        )?;
                    }
                    info = 0;
                }
            }
            d[i] = (d[i]).abs();
            i += st_;
        }
    }
    icmpq2 = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsub, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            st = iwork[i];
            st1 = (st - 1);
            nsize = iwork[((sizei + i) - 1)];
            bxst = (bx + st1);
            if (nsize == 1) {
                {
                    let w2_ = swin(work, (bxst - 1), nrhs, n);
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ =
                        swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                    let w4_o = w4_.clone();
                    dcopy(nrhs, &w2_, i32::signum(n), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
            } else if (nsize <= smlsiz) {
                {
                    let w2_ld = (n).max(1);

                    let w4_ld = (n).max(1);

                    let (w6_ld, w6_c) = (
                        (ldb).max(1),
                        (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                            .max(1)
                            + (ldb).max(1)
                            - 1)
                            / (ldb).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((vt + st1) - 1).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(
                                ((work.len() as i32 - ((vt + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                                i32::max(1, i32::max((nsize), (nsize))),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (bxst - 1).max(0) as usize,
                            (w4_ld) as usize,
                            (i32::min(
                                ((work.len() as i32 - (bxst - 1)).max(1) + w4_ld - 1) / w4_ld,
                                i32::max(1, i32::max((nrhs), (nsize))),
                            )) as usize,
                        );
                        let (o2_, l2_, c2_) = (
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                            (w6_ld) as usize,
                            (i32::min(w6_c, i32::max(1, (nrhs)))) as usize,
                        );
                        let (s0_, s1_) =
                            crate::helpers::win::split2_mut(work.get_data_mut(), o0_, o1_);
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nsize,
                            nrhs,
                            nsize,
                            one,
                            &MatRef::new(&*s0_, l0_, l0_, c0_),
                            n,
                            &MatRef::new(&*s1_, l1_, l1_, c1_),
                            n,
                            zero,
                            &mut MatMut::new(&mut b.get_data_mut()[o2_..], l2_, l2_, c2_),
                            ldb,
                        )?;
                    }
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ =
                        mwin(work, (bxst - 1), w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                            .max(1)
                            + (ldb).max(1)
                            - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (n).max(1);
                    let w6_ = mwin(
                        work,
                        ((u + st1) - 1),
                        w6_ld,
                        i32::min(
                            ((work.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                            i32::max(1, (smlsiz)),
                        ),
                    );
                    let w8_ld = (n).max(1);
                    let w8_ = mwin(
                        work,
                        ((vt + st1) - 1),
                        w8_ld,
                        i32::min(
                            ((work.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1) / w8_ld,
                            i32::max(1, (smlsiz) + 1),
                        ),
                    );
                    let w10_ = vwin(
                        iwork,
                        ((k + st1) - 1),
                        i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w12_ld = (n).max(1);
                    let w12_ = mwin(
                        work,
                        ((difl + st1) - 1),
                        w12_ld,
                        i32::min(
                            ((work.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1) / w12_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w14_ld = (n).max(1);
                    let w14_ = mwin(
                        work,
                        ((difr + st1) - 1),
                        w14_ld,
                        i32::min(
                            ((work.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1) / w14_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w16_ld = (n).max(1);
                    let w16_ = mwin(
                        work,
                        ((z + st1) - 1),
                        w16_ld,
                        i32::min(
                            ((work.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1) / w16_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w18_ld = (n).max(1);
                    let w18_ = mwin(
                        work,
                        ((poles + st1) - 1),
                        w18_ld,
                        i32::min(
                            ((work.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                / w18_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w20_ = vwin(
                        iwork,
                        ((givptr + st1) - 1),
                        i32::min(
                            iwork.len() as i32 - ((givptr + st1) - 1),
                            i32::max(1, (nsize)),
                        ),
                    );
                    let w22_ld = (n).max(1);
                    let w22_ = mwin(
                        iwork,
                        ((givcol + st1) - 1),
                        w22_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                / w22_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w24_ld = (n).max(1);
                    let w24_ = mwin(
                        iwork,
                        ((perm + st1) - 1),
                        w24_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                / w24_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w26_ld = (n).max(1);
                    let w26_ = mwin(
                        work,
                        ((givnum + st1) - 1),
                        w26_ld,
                        i32::min(
                            ((work.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                / w26_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w28_ = vwin(
                        work,
                        ((c + st1) - 1),
                        i32::min(work.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w30_ = vwin(
                        work,
                        ((s + st1) - 1),
                        i32::min(work.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w32_n = (nsize).max(1);
                    let mut w32_ = vwin(work, (nwork - 1), i32::min(w32_n, i32::max(1, (nsize))));
                    let w32_o = w32_.clone();
                    let w34_n = (3 * (nsize)).max(1);
                    let mut w34_ =
                        vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                    let w34_o = w34_.clone();
                    dlalsa(
                        icmpq2, smlsiz, nsize, nrhs, &mut w2_, n, &mut w4_, ldb, &w6_, n, &w8_,
                        &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_, &w28_,
                        &w30_, &mut w32_, &mut w34_,
                    )?;
                    info = 0;
                    mput_(
                        work,
                        (bxst - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                    mput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (nwork - 1),
                        i32::min(w32_n, i32::max(1, (nsize))),
                        &w32_,
                        &w32_o,
                    );
                    vput_(
                        iwork,
                        (iwk - 1),
                        i32::min(w34_n, i32::max(1, 3 * (nsize))),
                        &w34_,
                        &w34_o,
                    );
                }
                if (info != 0) {
                    {
                        return Ok((rank, info));
                    }
                }
            }
            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            dlascl(
                MatrixType::General,
                0,
                0,
                one,
                orgnrm,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        dlasrt(SortOrder::Decreasing, n, d)?;
        info = 0;
    }
    {
        dlascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
        info = 0;
    }
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Complex Single Precision implementation of `clalsd`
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
pub fn clalsd(
    uplo: Uplo,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    rcond: f32,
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
    let mut rank: i32 = 0;
    let mut bx: i32 = 0;
    let mut bxst: i32 = 0;
    let mut c: i32 = 0;
    let mut difl: i32 = 0;
    let mut difr: i32 = 0;
    let mut givcol: i32 = 0;
    let mut givnum: i32 = 0;
    let mut givptr: i32 = 0;
    let mut i: i32 = 0;
    let mut icmpq1: i32 = 0;
    let mut icmpq2: i32 = 0;
    let mut irwb: i32 = 0;
    let mut irwib: i32 = 0;
    let mut irwrb: i32 = 0;
    let mut irwu: i32 = 0;
    let mut irwvt: i32 = 0;
    let mut irwwrk: i32 = 0;
    let mut iwk: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut jimag: i32 = 0;
    let mut jreal: i32 = 0;
    let mut jrow: i32 = 0;
    let mut k: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nm1: i32 = 0;
    let mut nrwork: i32 = 0;
    let mut nsize: i32 = 0;
    let mut nsub: i32 = 0;
    let mut perm: i32 = 0;
    let mut poles: i32 = 0;
    let mut s: i32 = 0;
    let mut sizei: i32 = 0;
    let mut smlszp: i32 = 0;
    let mut sqre: i32 = 0;
    let mut st: i32 = 0;
    let mut st1: i32 = 0;
    let mut u: i32 = 0;
    let mut vt: i32 = 0;
    let mut z: i32 = 0;
    let mut cs: f32 = zero;
    let mut eps: f32 = zero;
    let mut orgnrm: f32 = zero;
    let mut r_: f32 = zero;
    let mut rcnd: f32 = zero;
    let mut sn: f32 = zero;
    let mut tol: f32 = zero;
    info = 0;
    if (n < 0) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if ((ldb < 1) || (ldb < n)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    }
    eps = slamch(MachineParam::Eps);
    if ((rcond <= zero) || (rcond >= one)) {
        rcnd = eps;
    } else {
        rcnd = rcond;
    }
    rank = 0;
    if (n == 0) {
        {
            return Ok((rank, info));
        }
    } else if (n == 1) {
        if (d[1_i32] == zero) {
            {
                claset(None, 1, nrhs, czero, czero, b, ldb);
            }
        } else {
            rank = 1;
            {
                clascl(MatrixType::General, 0, 0, d[1_i32], one, 1, nrhs, b, ldb)?;
                info = 0;
            }
            d[1_i32] = (d[1_i32]).abs();
        }
        {
            return Ok((rank, info));
        }
    }
    if (uplo == Uplo::Lower) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    slartg(d[i], e[i], &mut cs, &mut sn, &mut r_);
                }
                d[i] = r_;
                e[i] = (sn * d[(i + 1)]);
                d[(i + 1)] = (cs * d[(i + 1)]);
                if (nrhs == 1) {
                    {
                        let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        csrot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                        vput_(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                } else {
                    rwork[((i * 2) - 1)] = cs;
                    rwork[(i * 2)] = sn;
                }
                i += st_;
            }
        }
        if (nrhs > 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            cs = rwork[((j * 2) - 1)];
                            sn = rwork[(j * 2)];
                            {
                                let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                csrot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                                vput_(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            j += st_;
                        }
                    }
                    i += st_;
                }
            }
        }
    }
    nm1 = (n - 1);
    orgnrm = {
        let r_ = slanst(Norm::Max, n, d, e);
        r_
    };
    if (orgnrm == zero) {
        {
            claset(None, n, nrhs, czero, czero, b, ldb);
        }
        {
            return Ok((rank, info));
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            slascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        let (w2_ld, w2_c) = (
            (nm1).max(1),
            (((e.len() as i32 - 0).max(1) + (nm1).max(1) - 1) / (nm1).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            slascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                nm1,
                1,
                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                nm1,
            )?;
        }
        info = 0;
    }
    if (n <= smlsiz) {
        irwu = 1;
        irwvt = (irwu + (n * n));
        irwwrk = (irwvt + (n * n));
        irwrb = irwwrk;
        irwib = (irwrb + (n * nrhs));
        irwb = (irwib + (n * nrhs));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwu - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let a0_ = (irwu - 1).max(0) as usize;
                slaset(
                    None,
                    n,
                    n,
                    zero,
                    one,
                    &mut MatMut::new(
                        &mut rwork.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                );
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwvt - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let a0_ = (irwvt - 1).max(0) as usize;
                slaset(
                    None,
                    n,
                    n,
                    zero,
                    one,
                    &mut MatMut::new(
                        &mut rwork.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                );
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwvt - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let (w4_ld, w4_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwu - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let (w6_ld, w6_c) = (
                (1).max(1),
                (((rwork.len() as i32 - (irwwrk - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );

            let w8_n = (4 * (n)).max(1);
            let mut w8_ = vwin(rwork, (irwwrk - 1), i32::min(w8_n, i32::max(1, 4 * (n))));
            let w8_o = w8_.clone();
            let r_ = {
                let (vtb_, ub_) = crate::helpers::win::split2_mut(
                    rwork.get_data_mut(),
                    (irwvt - 1).max(0) as usize,
                    (irwu - 1).max(0) as usize,
                );
                let mut dc_ = [Default::default(); 1];
                slasdq(
                    Uplo::Upper,
                    0,
                    n,
                    n,
                    n,
                    0,
                    d,
                    e,
                    &mut MatMut::new(
                        vtb_,
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                    &mut MatMut::new(
                        ub_,
                        (w4_ld) as usize,
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                    &mut MatMut::new(&mut dc_, 1, 1, 1),
                    1,
                    &mut w8_,
                )?
            };
            info = r_;
            vput_(
                rwork,
                (irwwrk - 1),
                i32::min(w8_n, i32::max(1, 4 * (n))),
                &w8_,
                &w8_o,
            );
        }
        if (info != 0) {
            {
                return Ok((rank, info));
            }
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).real_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwu - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwu - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwrb - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).imag_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwu - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwu - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwib - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        jreal = (irwrb - 1);
        jimag = (irwib - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        jreal = (jreal + 1);
                        jimag = (jimag + 1);
                        b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        tol = (rcnd
            * (d[{
                let r_ = isamax(n, d, 1);
                r_
            }])
            .abs());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (d[i] <= tol) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            claset(
                                None,
                                1,
                                nrhs,
                                czero,
                                czero,
                                &mut MatMut::new(
                                    &mut b.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldb,
                            );
                        }
                    }
                } else {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            clascl(
                                MatrixType::General,
                                0,
                                0,
                                d[i],
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    rank = (rank + 1);
                }
                i += st_;
            }
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).real_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwvt - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwvt - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwrb - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).imag_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwvt - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwvt - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwib - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            sgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        jreal = (irwrb - 1);
        jimag = (irwib - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        jreal = (jreal + 1);
                        jimag = (jimag + 1);
                        b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (0).max(0) as usize,
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    orgnrm,
                    n,
                    1,
                    &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                )?;
            }
            info = 0;
        }
        {
            slasrt(SortOrder::Decreasing, n, d)?;
            info = 0;
        }
        {
            clascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
            info = 0;
        }
        {
            return Ok((rank, info));
        }
    }
    nlvl = (toi(((fr(n) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1);
    smlszp = (smlsiz + 1);
    u = 1;
    vt = (1 + (smlsiz * n));
    difl = (vt + (smlszp * n));
    difr = (difl + (nlvl * n));
    z = (difr + ((nlvl * n) * 2));
    c = (z + (nlvl * n));
    s = (c + n);
    poles = (s + n);
    givnum = (poles + ((2 * nlvl) * n));
    nrwork = (givnum + ((2 * nlvl) * n));
    bx = 1;
    irwrb = nrwork;
    irwib = (irwrb + (smlsiz * nrhs));
    irwb = (irwib + (smlsiz * nrhs));
    sizei = (1 + n);
    k = (sizei + n);
    givptr = (k + n);
    perm = (givptr + n);
    givcol = (perm + (nlvl * n));
    iwk = (givcol + ((nlvl * n) * 2));
    st = 1;
    sqre = 0;
    icmpq1 = 1;
    icmpq2 = 0;
    nsub = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() < eps) {
                d[i] = fsign(eps, d[i]);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nm1, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (((e[i]).abs() < eps) || (i == nm1)) {
                nsub = (nsub + 1);
                iwork[nsub] = st;
                if (i < nm1) {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else if ((e[i]).abs() >= eps) {
                    nsize = ((n - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                    nsub = (nsub + 1);
                    iwork[nsub] = n;
                    iwork[((sizei + nsub) - 1)] = 1;
                    {
                        let w2_ = swin(b, (n - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + nm1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + nm1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                }
                st1 = (st - 1);
                if (nsize == 1) {
                    {
                        let w2_ =
                            swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + st1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        ccopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + st1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                } else if (nsize <= smlsiz) {
                    {
                        let (w2_ld, w2_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = ((vt + st1) - 1).max(0) as usize;
                            slaset(
                                None,
                                nsize,
                                nsize,
                                zero,
                                one,
                                &mut MatMut::new(
                                    &mut rwork.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = ((u + st1) - 1).max(0) as usize;
                            slaset(
                                None,
                                nsize,
                                nsize,
                                zero,
                                one,
                                &mut MatMut::new(
                                    &mut rwork.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = ((nsize) - 1).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w10_ld, w10_c) = (
                            (1).max(1),
                            (((rwork.len() as i32 - (nrwork - 1)).max(1) + (1).max(1) - 1)
                                / (1).max(1))
                            .max(1),
                        );

                        let w12_n = (4 * (nsize)).max(1);
                        let mut w12_ = vwin(
                            rwork,
                            (nrwork - 1),
                            i32::min(w12_n, i32::max(1, 4 * (nsize))),
                        );
                        let w12_o = w12_.clone();
                        let r_ = {
                            let (vtb_, ub_) = crate::helpers::win::split2_mut(
                                rwork.get_data_mut(),
                                ((vt + st1) - 1).max(0) as usize,
                                ((u + st1) - 1).max(0) as usize,
                            );
                            let mut dc_ = [Default::default(); 1];
                            slasdq(
                                Uplo::Upper,
                                0,
                                nsize,
                                nsize,
                                nsize,
                                0,
                                &mut w2_,
                                &mut w4_,
                                &mut MatMut::new(
                                    vtb_,
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                                &mut MatMut::new(
                                    ub_,
                                    (w8_ld) as usize,
                                    (w8_ld) as usize,
                                    (i32::min(w8_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                                &mut MatMut::new(&mut dc_, 1, 1, 1),
                                1,
                                &mut w12_,
                            )?
                        };
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            (nrwork - 1),
                            i32::min(w12_n, i32::max(1, 4 * (nsize))),
                            &w12_,
                            &w12_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    j = (irwb - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (n).max(1);
                        let w2_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w2_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                                i32::max(1, i32::max((nsize), (nsize))),
                            ),
                        );
                        let w4_ld = (nsize).max(1);
                        let w4_ = mwin(
                            rwork,
                            (irwb - 1),
                            w4_ld,
                            i32::min(
                                ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                                i32::max(1, i32::max((nrhs), (nsize))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (nsize).max(1),
                            (((rwork.len() as i32 - (irwrb - 1)).max(1) + (nsize).max(1) - 1)
                                / (nsize).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            rwork,
                            (irwrb - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                        );
                        let w6_o = w6_.clone();
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nsize,
                            nrhs,
                            nsize,
                            one,
                            &w2_,
                            n,
                            &w4_,
                            nsize,
                            zero,
                            &mut w6_,
                            nsize,
                        )?;
                        mput_(
                            rwork,
                            (irwrb - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    j = (irwb - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (n).max(1);
                        let w2_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w2_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                                i32::max(1, i32::max((nsize), (nsize))),
                            ),
                        );
                        let w4_ld = (nsize).max(1);
                        let w4_ = mwin(
                            rwork,
                            (irwb - 1),
                            w4_ld,
                            i32::min(
                                ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                                i32::max(1, i32::max((nrhs), (nsize))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (nsize).max(1),
                            (((rwork.len() as i32 - (irwib - 1)).max(1) + (nsize).max(1) - 1)
                                / (nsize).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            rwork,
                            (irwib - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                        );
                        let w6_o = w6_.clone();
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nsize,
                            nrhs,
                            nsize,
                            one,
                            &w2_,
                            n,
                            &w4_,
                            nsize,
                            zero,
                            &mut w6_,
                            nsize,
                        )?;
                        mput_(
                            rwork,
                            (irwib - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    jreal = (irwrb - 1);
                    jimag = (irwib - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    jreal = (jreal + 1);
                                    jimag = (jimag + 1);
                                    b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldb).max(1);

                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((bx + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ = ((bx + st1) - 1).max(0) as usize;
                            clacpy(
                                None,
                                nsize,
                                nrhs,
                                &MatRef::new(
                                    &b.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (nrhs)),
                                    )) as usize,
                                ),
                                ldb,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                } else {
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (st - 1)).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                        );
                        let w6_o = w6_.clone();
                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w8_ = mwin(
                            rwork,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                        );
                        let w8_o = w8_.clone();
                        let w10_n = (nsize).max(1);
                        let mut w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                        );
                        let w10_o = w10_.clone();
                        let (w12_ld, w12_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((difl + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w12_ = mwin(rwork, ((difl + st1) - 1), w12_ld, w12_c);
                        let w12_o = w12_.clone();
                        let (w14_ld, w14_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((difr + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w14_ = mwin(
                            rwork,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w14_o = w14_.clone();
                        let (w16_ld, w16_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((z + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w16_ = mwin(
                            rwork,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                        );
                        let w16_o = w16_.clone();
                        let (w18_ld, w18_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((poles + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w18_ = mwin(
                            rwork,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w18_o = w18_.clone();
                        let w20_n = (nsize).max(1);
                        let mut w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                        );
                        let w20_o = w20_.clone();
                        let (w22_ld, w22_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w22_o = w22_.clone();
                        let (w24_ld, w24_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                        );
                        let w24_o = w24_.clone();
                        let (w26_ld, w26_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((givnum + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w26_ = mwin(
                            rwork,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w26_o = w26_.clone();
                        let w28_n = (nsize).max(1);
                        let mut w28_ = vwin(
                            rwork,
                            ((c + st1) - 1),
                            i32::min(w28_n, i32::max(1, (nsize))),
                        );
                        let w28_o = w28_.clone();
                        let w30_n = (nsize).max(1);
                        let mut w30_ = vwin(
                            rwork,
                            ((s + st1) - 1),
                            i32::min(w30_n, i32::max(1, (nsize))),
                        );
                        let w30_o = w30_.clone();
                        let w32_n = ((6 * (nsize)) + (((smlsiz) + 1) * ((smlsiz) + 1))).max(1);
                        let mut w32_ = vwin(
                            rwork,
                            (nrwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                        );
                        let w32_o = w32_.clone();
                        let w34_n = (7 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 7 * (nsize))));
                        let w34_o = w34_.clone();
                        let r_ = slasda(
                            icmpq1, smlsiz, nsize, sqre, &mut w2_, &mut w4_, &mut w6_, n, &mut w8_,
                            &mut w10_, &mut w12_, &mut w14_, &mut w16_, &mut w18_, &mut w20_,
                            &mut w22_, n, &mut w24_, &mut w26_, &mut w28_, &mut w30_, &mut w32_,
                            &mut w34_,
                        )?;
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        mput_(
                            rwork,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                            &w6_,
                            &w6_o,
                        );
                        mput_(
                            rwork,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                            &w8_,
                            &w8_o,
                        );
                        vput_(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                            &w10_,
                            &w10_o,
                        );
                        mput_(rwork, ((difl + st1) - 1), w12_ld, w12_c, &w12_, &w12_o);
                        mput_(
                            rwork,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                            &w14_,
                            &w14_o,
                        );
                        mput_(
                            rwork,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                            &w16_,
                            &w16_o,
                        );
                        mput_(
                            rwork,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                            &w18_,
                            &w18_o,
                        );
                        vput_(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                            &w20_,
                            &w20_o,
                        );
                        mput_(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                            &w22_,
                            &w22_o,
                        );
                        mput_(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                            &w24_,
                            &w24_o,
                        );
                        mput_(
                            rwork,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                            &w26_,
                            &w26_o,
                        );
                        vput_(
                            rwork,
                            ((c + st1) - 1),
                            i32::min(w28_n, i32::max(1, (nsize))),
                            &w28_,
                            &w28_o,
                        );
                        vput_(
                            rwork,
                            ((s + st1) - 1),
                            i32::min(w30_n, i32::max(1, (nsize))),
                            &w30_,
                            &w30_o,
                        );
                        vput_(
                            rwork,
                            (nrwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                            &w32_,
                            &w32_o,
                        );
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 7 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    bxst = (bx + st1);
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                        );
                        let w2_o = w2_.clone();
                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w4_ =
                            mwin(work, (bxst - 1), w4_ld, i32::min(w4_c, i32::max(1, (nrhs))));
                        let w4_o = w4_.clone();
                        let w6_ld = (n).max(1);
                        let w6_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                                i32::max(1, (smlsiz)),
                            ),
                        );
                        let w8_ld = (n).max(1);
                        let w8_ = mwin(
                            rwork,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1)
                                    / w8_ld,
                                i32::max(1, (smlsiz) + 1),
                            ),
                        );
                        let w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w12_ld = (n).max(1);
                        let w12_ = mwin(
                            rwork,
                            ((difl + st1) - 1),
                            w12_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1)
                                    / w12_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w14_ld = (n).max(1);
                        let w14_ = mwin(
                            rwork,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1)
                                    / w14_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w16_ld = (n).max(1);
                        let w16_ = mwin(
                            rwork,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1)
                                    / w16_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w18_ld = (n).max(1);
                        let w18_ = mwin(
                            rwork,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                    / w18_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(
                                iwork.len() as i32 - ((givptr + st1) - 1),
                                i32::max(1, (nsize)),
                            ),
                        );
                        let w22_ld = (n).max(1);
                        let w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                    / w22_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w24_ld = (n).max(1);
                        let w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                    / w24_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w26_ld = (n).max(1);
                        let w26_ = mwin(
                            rwork,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                    / w26_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w28_ = vwin(
                            rwork,
                            ((c + st1) - 1),
                            i32::min(rwork.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w30_ = vwin(
                            rwork,
                            ((s + st1) - 1),
                            i32::min(rwork.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w32_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                        let mut w32_ = vwin(rwork, (nrwork - 1), w32_n);
                        let w32_o = w32_.clone();
                        let w34_n = (3 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                        let w34_o = w34_.clone();
                        clalsa(
                            icmpq2, smlsiz, nsize, nrhs, &mut w2_, ldb, &mut w4_, n, &w6_, n, &w8_,
                            &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_,
                            &w28_, &w30_, &mut w32_, &mut w34_,
                        )?;
                        info = 0;
                        mput_(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                            &w2_,
                            &w2_o,
                        );
                        mput_(
                            work,
                            (bxst - 1),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (nrhs))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(rwork, (nrwork - 1), w32_n, &w32_, &w32_o);
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 3 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                }
                st = (i + 1);
            }
            i += st_;
        }
    }
    tol = (rcnd
        * (d[{
            let r_ = isamax(n, d, 1);
            r_
        }])
        .abs());
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() <= tol) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (((bx + i) - 1) - 1).max(0) as usize;
                        claset(
                            None,
                            1,
                            nrhs,
                            czero,
                            czero,
                            &mut MatMut::new(
                                &mut work.get_data_mut()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            n,
                        );
                    }
                }
            } else {
                rank = (rank + 1);
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((bx + i) - 1) - 1).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                        );
                        clascl(
                            MatrixType::General,
                            0,
                            0,
                            d[i],
                            one,
                            1,
                            nrhs,
                            &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        )?;
                    }
                    info = 0;
                }
            }
            d[i] = (d[i]).abs();
            i += st_;
        }
    }
    icmpq2 = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsub, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            st = iwork[i];
            st1 = (st - 1);
            nsize = iwork[((sizei + i) - 1)];
            bxst = (bx + st1);
            if (nsize == 1) {
                {
                    let w2_ = swin(work, (bxst - 1), nrhs, n);
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ =
                        swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                    let w4_o = w4_.clone();
                    ccopy(nrhs, &w2_, i32::signum(n), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
            } else if (nsize <= smlsiz) {
                j = ((bxst - n) - 1);
                jreal = (irwb - 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        j = (j + n);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nsize, 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                rwork[jreal] = (work[(j + jrow)]).real_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        rwork,
                        ((vt + st1) - 1),
                        w2_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((nsize), (nsize))),
                        ),
                    );
                    let w4_ld = (nsize).max(1);
                    let w4_ = mwin(
                        rwork,
                        (irwb - 1),
                        w4_ld,
                        i32::min(
                            ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                            i32::max(1, i32::max((nrhs), (nsize))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (nsize).max(1),
                        (((rwork.len() as i32 - (irwrb - 1)).max(1) + (nsize).max(1) - 1)
                            / (nsize).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        rwork,
                        (irwrb - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                    );
                    let w6_o = w6_.clone();
                    sgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        nsize,
                        nrhs,
                        nsize,
                        one,
                        &w2_,
                        n,
                        &w4_,
                        nsize,
                        zero,
                        &mut w6_,
                        nsize,
                    )?;
                    mput_(
                        rwork,
                        (irwrb - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                        &w6_,
                        &w6_o,
                    );
                }
                j = ((bxst - n) - 1);
                jimag = (irwb - 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        j = (j + n);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nsize, 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jimag = (jimag + 1);
                                rwork[jimag] = (work[(j + jrow)]).imag_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        rwork,
                        ((vt + st1) - 1),
                        w2_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((nsize), (nsize))),
                        ),
                    );
                    let w4_ld = (nsize).max(1);
                    let w4_ = mwin(
                        rwork,
                        (irwb - 1),
                        w4_ld,
                        i32::min(
                            ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                            i32::max(1, i32::max((nrhs), (nsize))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (nsize).max(1),
                        (((rwork.len() as i32 - (irwib - 1)).max(1) + (nsize).max(1) - 1)
                            / (nsize).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        rwork,
                        (irwib - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                    );
                    let w6_o = w6_.clone();
                    sgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        nsize,
                        nrhs,
                        nsize,
                        one,
                        &w2_,
                        n,
                        &w4_,
                        nsize,
                        zero,
                        &mut w6_,
                        nsize,
                    )?;
                    mput_(
                        rwork,
                        (irwib - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                        &w6_,
                        &w6_o,
                    );
                }
                jreal = (irwrb - 1);
                jimag = (irwib - 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                jimag = (jimag + 1);
                                b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ =
                        mwin(work, (bxst - 1), w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                            .max(1)
                            + (ldb).max(1)
                            - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (n).max(1);
                    let w6_ = mwin(
                        rwork,
                        ((u + st1) - 1),
                        w6_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                            i32::max(1, (smlsiz)),
                        ),
                    );
                    let w8_ld = (n).max(1);
                    let w8_ = mwin(
                        rwork,
                        ((vt + st1) - 1),
                        w8_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1) / w8_ld,
                            i32::max(1, (smlsiz) + 1),
                        ),
                    );
                    let w10_ = vwin(
                        iwork,
                        ((k + st1) - 1),
                        i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w12_ld = (n).max(1);
                    let w12_ = mwin(
                        rwork,
                        ((difl + st1) - 1),
                        w12_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1)
                                / w12_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w14_ld = (n).max(1);
                    let w14_ = mwin(
                        rwork,
                        ((difr + st1) - 1),
                        w14_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1)
                                / w14_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w16_ld = (n).max(1);
                    let w16_ = mwin(
                        rwork,
                        ((z + st1) - 1),
                        w16_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1) / w16_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w18_ld = (n).max(1);
                    let w18_ = mwin(
                        rwork,
                        ((poles + st1) - 1),
                        w18_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                / w18_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w20_ = vwin(
                        iwork,
                        ((givptr + st1) - 1),
                        i32::min(
                            iwork.len() as i32 - ((givptr + st1) - 1),
                            i32::max(1, (nsize)),
                        ),
                    );
                    let w22_ld = (n).max(1);
                    let w22_ = mwin(
                        iwork,
                        ((givcol + st1) - 1),
                        w22_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                / w22_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w24_ld = (n).max(1);
                    let w24_ = mwin(
                        iwork,
                        ((perm + st1) - 1),
                        w24_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                / w24_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w26_ld = (n).max(1);
                    let w26_ = mwin(
                        rwork,
                        ((givnum + st1) - 1),
                        w26_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                / w26_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w28_ = vwin(
                        rwork,
                        ((c + st1) - 1),
                        i32::min(rwork.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w30_ = vwin(
                        rwork,
                        ((s + st1) - 1),
                        i32::min(rwork.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w32_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                    let mut w32_ = vwin(rwork, (nrwork - 1), w32_n);
                    let w32_o = w32_.clone();
                    let w34_n = (3 * (nsize)).max(1);
                    let mut w34_ =
                        vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                    let w34_o = w34_.clone();
                    clalsa(
                        icmpq2, smlsiz, nsize, nrhs, &mut w2_, n, &mut w4_, ldb, &w6_, n, &w8_,
                        &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_, &w28_,
                        &w30_, &mut w32_, &mut w34_,
                    )?;
                    info = 0;
                    mput_(
                        work,
                        (bxst - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                    mput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(rwork, (nrwork - 1), w32_n, &w32_, &w32_o);
                    vput_(
                        iwork,
                        (iwk - 1),
                        i32::min(w34_n, i32::max(1, 3 * (nsize))),
                        &w34_,
                        &w34_o,
                    );
                }
                if (info != 0) {
                    {
                        return Ok((rank, info));
                    }
                }
            }
            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            slascl(
                MatrixType::General,
                0,
                0,
                one,
                orgnrm,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        slasrt(SortOrder::Decreasing, n, d)?;
        info = 0;
    }
    {
        clascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
        info = 0;
    }
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Complex Double Precision implementation of `zlalsd`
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
pub fn zlalsd(
    uplo: Uplo,
    smlsiz: i32,
    n: i32,
    nrhs: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    rcond: f64,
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
    let mut rank: i32 = 0;
    let mut bx: i32 = 0;
    let mut bxst: i32 = 0;
    let mut c: i32 = 0;
    let mut difl: i32 = 0;
    let mut difr: i32 = 0;
    let mut givcol: i32 = 0;
    let mut givnum: i32 = 0;
    let mut givptr: i32 = 0;
    let mut i: i32 = 0;
    let mut icmpq1: i32 = 0;
    let mut icmpq2: i32 = 0;
    let mut irwb: i32 = 0;
    let mut irwib: i32 = 0;
    let mut irwrb: i32 = 0;
    let mut irwu: i32 = 0;
    let mut irwvt: i32 = 0;
    let mut irwwrk: i32 = 0;
    let mut iwk: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut jimag: i32 = 0;
    let mut jreal: i32 = 0;
    let mut jrow: i32 = 0;
    let mut k: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nm1: i32 = 0;
    let mut nrwork: i32 = 0;
    let mut nsize: i32 = 0;
    let mut nsub: i32 = 0;
    let mut perm: i32 = 0;
    let mut poles: i32 = 0;
    let mut s: i32 = 0;
    let mut sizei: i32 = 0;
    let mut smlszp: i32 = 0;
    let mut sqre: i32 = 0;
    let mut st: i32 = 0;
    let mut st1: i32 = 0;
    let mut u: i32 = 0;
    let mut vt: i32 = 0;
    let mut z: i32 = 0;
    let mut cs: f64 = zero;
    let mut eps: f64 = zero;
    let mut orgnrm: f64 = zero;
    let mut rcnd: f64 = zero;
    let mut r_: f64 = zero;
    let mut sn: f64 = zero;
    let mut tol: f64 = zero;
    info = 0;
    if (n < 0) {
        info = -(3);
    } else if (nrhs < 1) {
        info = -(4);
    } else if ((ldb < 1) || (ldb < n)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    }
    eps = dlamch(MachineParam::Eps);
    if ((rcond <= zero) || (rcond >= one)) {
        rcnd = eps;
    } else {
        rcnd = rcond;
    }
    rank = 0;
    if (n == 0) {
        {
            return Ok((rank, info));
        }
    } else if (n == 1) {
        if (d[1_i32] == zero) {
            {
                zlaset(None, 1, nrhs, czero, czero, b, ldb);
            }
        } else {
            rank = 1;
            {
                zlascl(MatrixType::General, 0, 0, d[1_i32], one, 1, nrhs, b, ldb)?;
                info = 0;
            }
            d[1_i32] = (d[1_i32]).abs();
        }
        {
            return Ok((rank, info));
        }
    }
    if (uplo == Uplo::Lower) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    dlartg(d[i], e[i], &mut cs, &mut sn, &mut r_);
                }
                d[i] = r_;
                e[i] = (sn * d[(i + 1)]);
                d[(i + 1)] = (cs * d[(i + 1)]);
                if (nrhs == 1) {
                    {
                        let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        zdrot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                        vput_(
                            b,
                            (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            b,
                            ((i + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                } else {
                    rwork[((i * 2) - 1)] = cs;
                    rwork[(i * 2)] = sn;
                }
                i += st_;
            }
        }
        if (nrhs > 1) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            cs = rwork[((j * 2) - 1)];
                            sn = rwork[(j * 2)];
                            {
                                let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                zdrot(1, &mut w2_, 1, &mut w4_, 1, cs, sn);
                                vput_(
                                    b,
                                    (j - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(
                                    b,
                                    ((j + 1) - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            j += st_;
                        }
                    }
                    i += st_;
                }
            }
        }
    }
    nm1 = (n - 1);
    orgnrm = {
        let r_ = dlanst(Norm::Max, n, d, e);
        r_
    };
    if (orgnrm == zero) {
        {
            zlaset(None, n, nrhs, czero, czero, b, ldb);
        }
        {
            return Ok((rank, info));
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            dlascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        let (w2_ld, w2_c) = (
            (nm1).max(1),
            (((e.len() as i32 - 0).max(1) + (nm1).max(1) - 1) / (nm1).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            dlascl(
                MatrixType::General,
                0,
                0,
                orgnrm,
                one,
                nm1,
                1,
                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                nm1,
            )?;
        }
        info = 0;
    }
    if (n <= smlsiz) {
        irwu = 1;
        irwvt = (irwu + (n * n));
        irwwrk = (irwvt + (n * n));
        irwrb = irwwrk;
        irwib = (irwrb + (n * nrhs));
        irwb = (irwib + (n * nrhs));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwu - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let a0_ = (irwu - 1).max(0) as usize;
                dlaset(
                    None,
                    n,
                    n,
                    zero,
                    one,
                    &mut MatMut::new(
                        &mut rwork.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                );
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwvt - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let a0_ = (irwvt - 1).max(0) as usize;
                dlaset(
                    None,
                    n,
                    n,
                    zero,
                    one,
                    &mut MatMut::new(
                        &mut rwork.get_data_mut()[a0_..],
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                );
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwvt - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let (w4_ld, w4_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwu - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            let (w6_ld, w6_c) = (
                (1).max(1),
                (((rwork.len() as i32 - (irwwrk - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );

            let w8_n = (4 * (n)).max(1);
            let mut w8_ = vwin(rwork, (irwwrk - 1), i32::min(w8_n, i32::max(1, 4 * (n))));
            let w8_o = w8_.clone();
            let r_ = {
                let (vtb_, ub_) = crate::helpers::win::split2_mut(
                    rwork.get_data_mut(),
                    (irwvt - 1).max(0) as usize,
                    (irwu - 1).max(0) as usize,
                );
                let mut dc_ = [Default::default(); 1];
                dlasdq(
                    Uplo::Upper,
                    0,
                    n,
                    n,
                    n,
                    0,
                    d,
                    e,
                    &mut MatMut::new(
                        vtb_,
                        (w2_ld) as usize,
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                    &mut MatMut::new(
                        ub_,
                        (w4_ld) as usize,
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (n)))) as usize,
                    ),
                    n,
                    &mut MatMut::new(&mut dc_, 1, 1, 1),
                    1,
                    &mut w8_,
                )?
            };
            info = r_;
            vput_(
                rwork,
                (irwwrk - 1),
                i32::min(w8_n, i32::max(1, 4 * (n))),
                &w8_,
                &w8_o,
            );
        }
        if (info != 0) {
            {
                return Ok((rank, info));
            }
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).real_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwu - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwu - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwrb - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).imag_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwu - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwu - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwib - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        jreal = (irwrb - 1);
        jimag = (irwib - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        jreal = (jreal + 1);
                        jimag = (jimag + 1);
                        b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        tol = (rcnd
            * (d[{
                let r_ = idamax(n, d, 1);
                r_
            }])
            .abs());
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (d[i] <= tol) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            zlaset(
                                None,
                                1,
                                nrhs,
                                czero,
                                czero,
                                &mut MatMut::new(
                                    &mut b.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                ldb,
                            );
                        }
                    }
                } else {
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            );
                            zlascl(
                                MatrixType::General,
                                0,
                                0,
                                d[i],
                                one,
                                1,
                                nrhs,
                                &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldb,
                            )?;
                        }
                        info = 0;
                    }
                    rank = (rank + 1);
                }
                i += st_;
            }
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).real_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwvt - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwvt - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwrb - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwrb - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        j = (irwb - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        j = (j + 1);
                        rwork[j] = (b[(jrow, jcol)]).imag_part();
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                rwork,
                (irwvt - 1),
                w2_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwvt - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, i32::max((n), (n))),
                ),
            );
            let w4_ld = (n).max(1);
            let w4_ = mwin(
                rwork,
                (irwb - 1),
                w4_ld,
                i32::min(
                    ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                    i32::max(1, i32::max((nrhs), (n))),
                ),
            );
            let (w6_ld, w6_c) = (
                (n).max(1),
                (((rwork.len() as i32 - (irwib - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w6_ = mwin(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
            );
            let w6_o = w6_.clone();
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                one,
                &w2_,
                n,
                &w4_,
                n,
                zero,
                &mut w6_,
                n,
            )?;
            mput_(
                rwork,
                (irwib - 1),
                w6_ld,
                i32::min(w6_c, i32::max(1, (nrhs))),
                &w6_,
                &w6_o,
            );
        }
        jreal = (irwrb - 1);
        jimag = (irwib - 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    jrow = lo_;
                    while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                        jreal = (jreal + 1);
                        jimag = (jimag + 1);
                        b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                        jrow += st_;
                    }
                }
                jcol += st_;
            }
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (0).max(0) as usize,
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    orgnrm,
                    n,
                    1,
                    &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                )?;
            }
            info = 0;
        }
        {
            dlasrt(SortOrder::Decreasing, n, d)?;
            info = 0;
        }
        {
            zlascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
            info = 0;
        }
        {
            return Ok((rank, info));
        }
    }
    nlvl = (toi(((fr(n) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1);
    smlszp = (smlsiz + 1);
    u = 1;
    vt = (1 + (smlsiz * n));
    difl = (vt + (smlszp * n));
    difr = (difl + (nlvl * n));
    z = (difr + ((nlvl * n) * 2));
    c = (z + (nlvl * n));
    s = (c + n);
    poles = (s + n);
    givnum = (poles + ((2 * nlvl) * n));
    nrwork = (givnum + ((2 * nlvl) * n));
    bx = 1;
    irwrb = nrwork;
    irwib = (irwrb + (smlsiz * nrhs));
    irwb = (irwib + (smlsiz * nrhs));
    sizei = (1 + n);
    k = (sizei + n);
    givptr = (k + n);
    perm = (givptr + n);
    givcol = (perm + (nlvl * n));
    iwk = (givcol + ((nlvl * n) * 2));
    st = 1;
    sqre = 0;
    icmpq1 = 1;
    icmpq2 = 0;
    nsub = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() < eps) {
                d[i] = fsign(eps, d[i]);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nm1, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (((e[i]).abs() < eps) || (i == nm1)) {
                nsub = (nsub + 1);
                iwork[nsub] = st;
                if (i < nm1) {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else if ((e[i]).abs() >= eps) {
                    nsize = ((n - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                } else {
                    nsize = ((i - st) + 1);
                    iwork[((sizei + nsub) - 1)] = nsize;
                    nsub = (nsub + 1);
                    iwork[nsub] = n;
                    iwork[((sizei + nsub) - 1)] = 1;
                    {
                        let w2_ = swin(b, (n - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + nm1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + nm1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                }
                st1 = (st - 1);
                if (nsize == 1) {
                    {
                        let w2_ =
                            swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                        let w4_n = (1 + (((nrhs) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, ((bx + st1) - 1), nrhs, n);
                        let w4_o = w4_.clone();
                        zcopy(nrhs, &w2_, i32::signum(ldb), &mut w4_, i32::signum(n));
                        sput_(work, ((bx + st1) - 1), nrhs, n, &w4_, &w4_o);
                    }
                } else if (nsize <= smlsiz) {
                    {
                        let (w2_ld, w2_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = ((vt + st1) - 1).max(0) as usize;
                            dlaset(
                                None,
                                nsize,
                                nsize,
                                zero,
                                one,
                                &mut MatMut::new(
                                    &mut rwork.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ = ((u + st1) - 1).max(0) as usize;
                            dlaset(
                                None,
                                nsize,
                                nsize,
                                zero,
                                one,
                                &mut MatMut::new(
                                    &mut rwork.get_data_mut()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = ((nsize) - 1).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        let (w10_ld, w10_c) = (
                            (1).max(1),
                            (((rwork.len() as i32 - (nrwork - 1)).max(1) + (1).max(1) - 1)
                                / (1).max(1))
                            .max(1),
                        );

                        let w12_n = (4 * (nsize)).max(1);
                        let mut w12_ = vwin(
                            rwork,
                            (nrwork - 1),
                            i32::min(w12_n, i32::max(1, 4 * (nsize))),
                        );
                        let w12_o = w12_.clone();
                        let r_ = {
                            let (vtb_, ub_) = crate::helpers::win::split2_mut(
                                rwork.get_data_mut(),
                                ((vt + st1) - 1).max(0) as usize,
                                ((u + st1) - 1).max(0) as usize,
                            );
                            let mut dc_ = [Default::default(); 1];
                            dlasdq(
                                Uplo::Upper,
                                0,
                                nsize,
                                nsize,
                                nsize,
                                0,
                                &mut w2_,
                                &mut w4_,
                                &mut MatMut::new(
                                    vtb_,
                                    (w6_ld) as usize,
                                    (w6_ld) as usize,
                                    (i32::min(w6_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                                &mut MatMut::new(
                                    ub_,
                                    (w8_ld) as usize,
                                    (w8_ld) as usize,
                                    (i32::min(w8_c, i32::max(1, (nsize)))) as usize,
                                ),
                                n,
                                &mut MatMut::new(&mut dc_, 1, 1, 1),
                                1,
                                &mut w12_,
                            )?
                        };
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            (nrwork - 1),
                            i32::min(w12_n, i32::max(1, 4 * (nsize))),
                            &w12_,
                            &w12_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    j = (irwb - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).real_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (n).max(1);
                        let w2_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w2_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                                i32::max(1, i32::max((nsize), (nsize))),
                            ),
                        );
                        let w4_ld = (nsize).max(1);
                        let w4_ = mwin(
                            rwork,
                            (irwb - 1),
                            w4_ld,
                            i32::min(
                                ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                                i32::max(1, i32::max((nrhs), (nsize))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (nsize).max(1),
                            (((rwork.len() as i32 - (irwrb - 1)).max(1) + (nsize).max(1) - 1)
                                / (nsize).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            rwork,
                            (irwrb - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                        );
                        let w6_o = w6_.clone();
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nsize,
                            nrhs,
                            nsize,
                            one,
                            &w2_,
                            n,
                            &w4_,
                            nsize,
                            zero,
                            &mut w6_,
                            nsize,
                        )?;
                        mput_(
                            rwork,
                            (irwrb - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    j = (irwb - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    j = (j + 1);
                                    rwork[j] = (b[(jrow, jcol)]).imag_part();
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (n).max(1);
                        let w2_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w2_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                                i32::max(1, i32::max((nsize), (nsize))),
                            ),
                        );
                        let w4_ld = (nsize).max(1);
                        let w4_ = mwin(
                            rwork,
                            (irwb - 1),
                            w4_ld,
                            i32::min(
                                ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                                i32::max(1, i32::max((nrhs), (nsize))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (nsize).max(1),
                            (((rwork.len() as i32 - (irwib - 1)).max(1) + (nsize).max(1) - 1)
                                / (nsize).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            rwork,
                            (irwib - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                        );
                        let w6_o = w6_.clone();
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            nsize,
                            nrhs,
                            nsize,
                            one,
                            &w2_,
                            n,
                            &w4_,
                            nsize,
                            zero,
                            &mut w6_,
                            nsize,
                        )?;
                        mput_(
                            rwork,
                            (irwib - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (nrhs))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    jreal = (irwrb - 1);
                    jimag = (irwib - 1);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        jcol = lo_;
                        while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                                jrow = lo_;
                                while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                    jreal = (jreal + 1);
                                    jimag = (jimag + 1);
                                    b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                    jrow += st_;
                                }
                            }
                            jcol += st_;
                        }
                    }
                    {
                        let w2_ld = (ldb).max(1);

                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - ((bx + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );

                        {
                            let a0_ =
                                (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize;
                            let a1_ = ((bx + st1) - 1).max(0) as usize;
                            zlacpy(
                                None,
                                nsize,
                                nrhs,
                                &MatRef::new(
                                    &b.get_data()[a0_..],
                                    (w2_ld) as usize,
                                    (w2_ld) as usize,
                                    (i32::min(
                                        ((b.len() as i32
                                            - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (nrhs)),
                                    )) as usize,
                                ),
                                ldb,
                                &mut MatMut::new(
                                    &mut work.get_data_mut()[a1_..],
                                    (w4_ld) as usize,
                                    (w4_ld) as usize,
                                    (i32::min(w4_c, i32::max(1, (nrhs)))) as usize,
                                ),
                                n,
                            );
                        }
                    }
                } else {
                    {
                        let w2_n = (nsize).max(1);
                        let mut w2_ = vwin(d, (st - 1), i32::min(w2_n, i32::max(1, (nsize))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (st - 1)).max(1);
                        let mut w4_ = vwin(e, (st - 1), w4_n);
                        let w4_o = w4_.clone();
                        let (w6_ld, w6_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((u + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                        );
                        let w6_o = w6_.clone();
                        let (w8_ld, w8_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w8_ = mwin(
                            rwork,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                        );
                        let w8_o = w8_.clone();
                        let w10_n = (nsize).max(1);
                        let mut w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                        );
                        let w10_o = w10_.clone();
                        let (w12_ld, w12_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((difl + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w12_ = mwin(rwork, ((difl + st1) - 1), w12_ld, w12_c);
                        let w12_o = w12_.clone();
                        let (w14_ld, w14_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((difr + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w14_ = mwin(
                            rwork,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w14_o = w14_.clone();
                        let (w16_ld, w16_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((z + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w16_ = mwin(
                            rwork,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                        );
                        let w16_o = w16_.clone();
                        let (w18_ld, w18_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((poles + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w18_ = mwin(
                            rwork,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w18_o = w18_.clone();
                        let w20_n = (nsize).max(1);
                        let mut w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                        );
                        let w20_o = w20_.clone();
                        let (w22_ld, w22_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w22_o = w22_.clone();
                        let (w24_ld, w24_c) = (
                            (n).max(1),
                            (((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                        );
                        let w24_o = w24_.clone();
                        let (w26_ld, w26_c) = (
                            (n).max(1),
                            (((rwork.len() as i32 - ((givnum + st1) - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w26_ = mwin(
                            rwork,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                        );
                        let w26_o = w26_.clone();
                        let w28_n = (nsize).max(1);
                        let mut w28_ = vwin(
                            rwork,
                            ((c + st1) - 1),
                            i32::min(w28_n, i32::max(1, (nsize))),
                        );
                        let w28_o = w28_.clone();
                        let w30_n = (nsize).max(1);
                        let mut w30_ = vwin(
                            rwork,
                            ((s + st1) - 1),
                            i32::min(w30_n, i32::max(1, (nsize))),
                        );
                        let w30_o = w30_.clone();
                        let w32_n = ((6 * (nsize)) + (((smlsiz) + 1) * ((smlsiz) + 1))).max(1);
                        let mut w32_ = vwin(
                            rwork,
                            (nrwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                        );
                        let w32_o = w32_.clone();
                        let w34_n = (7 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 7 * (nsize))));
                        let w34_o = w34_.clone();
                        let r_ = dlasda(
                            icmpq1, smlsiz, nsize, sqre, &mut w2_, &mut w4_, &mut w6_, n, &mut w8_,
                            &mut w10_, &mut w12_, &mut w14_, &mut w16_, &mut w18_, &mut w20_,
                            &mut w22_, n, &mut w24_, &mut w26_, &mut w28_, &mut w30_, &mut w32_,
                            &mut w34_,
                        )?;
                        info = r_;
                        vput_(
                            d,
                            (st - 1),
                            i32::min(w2_n, i32::max(1, (nsize))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(e, (st - 1), w4_n, &w4_, &w4_o);
                        mput_(
                            rwork,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (smlsiz))),
                            &w6_,
                            &w6_o,
                        );
                        mput_(
                            rwork,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(w8_c, i32::max(1, (smlsiz) + 1)),
                            &w8_,
                            &w8_o,
                        );
                        vput_(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(w10_n, i32::max(1, (nsize))),
                            &w10_,
                            &w10_o,
                        );
                        mput_(rwork, ((difl + st1) - 1), w12_ld, w12_c, &w12_, &w12_o);
                        mput_(
                            rwork,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(w14_c, i32::max(1, 2 * (nlvl))),
                            &w14_,
                            &w14_o,
                        );
                        mput_(
                            rwork,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(w16_c, i32::max(1, (nlvl))),
                            &w16_,
                            &w16_o,
                        );
                        mput_(
                            rwork,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(w18_c, i32::max(1, 2 * (nlvl))),
                            &w18_,
                            &w18_o,
                        );
                        vput_(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(w20_n, i32::max(1, (nsize))),
                            &w20_,
                            &w20_o,
                        );
                        mput_(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(w22_c, i32::max(1, 2 * (nlvl))),
                            &w22_,
                            &w22_o,
                        );
                        mput_(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(w24_c, i32::max(1, (nlvl))),
                            &w24_,
                            &w24_o,
                        );
                        mput_(
                            rwork,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(w26_c, i32::max(1, 2 * (nlvl))),
                            &w26_,
                            &w26_o,
                        );
                        vput_(
                            rwork,
                            ((c + st1) - 1),
                            i32::min(w28_n, i32::max(1, (nsize))),
                            &w28_,
                            &w28_o,
                        );
                        vput_(
                            rwork,
                            ((s + st1) - 1),
                            i32::min(w30_n, i32::max(1, (nsize))),
                            &w30_,
                            &w30_o,
                        );
                        vput_(
                            rwork,
                            (nrwork - 1),
                            i32::min(
                                w32_n,
                                i32::max(1, 6 * (nsize) + ((smlsiz) + 1) * ((smlsiz) + 1)),
                            ),
                            &w32_,
                            &w32_o,
                        );
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 7 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                    bxst = (bx + st1);
                    {
                        let (w2_ld, w2_c) = (
                            (ldb).max(1),
                            (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                .max(1)
                                + (ldb).max(1)
                                - 1)
                                / (ldb).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                        );
                        let w2_o = w2_.clone();
                        let (w4_ld, w4_c) = (
                            (n).max(1),
                            (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1)
                                / (n).max(1))
                            .max(1),
                        );
                        let mut w4_ =
                            mwin(work, (bxst - 1), w4_ld, i32::min(w4_c, i32::max(1, (nrhs))));
                        let w4_o = w4_.clone();
                        let w6_ld = (n).max(1);
                        let w6_ = mwin(
                            rwork,
                            ((u + st1) - 1),
                            w6_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                                i32::max(1, (smlsiz)),
                            ),
                        );
                        let w8_ld = (n).max(1);
                        let w8_ = mwin(
                            rwork,
                            ((vt + st1) - 1),
                            w8_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1)
                                    / w8_ld,
                                i32::max(1, (smlsiz) + 1),
                            ),
                        );
                        let w10_ = vwin(
                            iwork,
                            ((k + st1) - 1),
                            i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w12_ld = (n).max(1);
                        let w12_ = mwin(
                            rwork,
                            ((difl + st1) - 1),
                            w12_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1)
                                    / w12_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w14_ld = (n).max(1);
                        let w14_ = mwin(
                            rwork,
                            ((difr + st1) - 1),
                            w14_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1)
                                    / w14_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w16_ld = (n).max(1);
                        let w16_ = mwin(
                            rwork,
                            ((z + st1) - 1),
                            w16_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1)
                                    / w16_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w18_ld = (n).max(1);
                        let w18_ = mwin(
                            rwork,
                            ((poles + st1) - 1),
                            w18_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                    / w18_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w20_ = vwin(
                            iwork,
                            ((givptr + st1) - 1),
                            i32::min(
                                iwork.len() as i32 - ((givptr + st1) - 1),
                                i32::max(1, (nsize)),
                            ),
                        );
                        let w22_ld = (n).max(1);
                        let w22_ = mwin(
                            iwork,
                            ((givcol + st1) - 1),
                            w22_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                    / w22_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w24_ld = (n).max(1);
                        let w24_ = mwin(
                            iwork,
                            ((perm + st1) - 1),
                            w24_ld,
                            i32::min(
                                ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                    / w24_ld,
                                i32::max(1, (nlvl)),
                            ),
                        );
                        let w26_ld = (n).max(1);
                        let w26_ = mwin(
                            rwork,
                            ((givnum + st1) - 1),
                            w26_ld,
                            i32::min(
                                ((rwork.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                    / w26_ld,
                                i32::max(1, 2 * (nlvl)),
                            ),
                        );
                        let w28_ = vwin(
                            rwork,
                            ((c + st1) - 1),
                            i32::min(rwork.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w30_ = vwin(
                            rwork,
                            ((s + st1) - 1),
                            i32::min(rwork.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                        );
                        let w32_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                        let mut w32_ = vwin(rwork, (nrwork - 1), w32_n);
                        let w32_o = w32_.clone();
                        let w34_n = (3 * (nsize)).max(1);
                        let mut w34_ =
                            vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                        let w34_o = w34_.clone();
                        zlalsa(
                            icmpq2, smlsiz, nsize, nrhs, &mut w2_, ldb, &mut w4_, n, &w6_, n, &w8_,
                            &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_,
                            &w28_, &w30_, &mut w32_, &mut w34_,
                        )?;
                        info = 0;
                        mput_(
                            b,
                            (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nrhs))),
                            &w2_,
                            &w2_o,
                        );
                        mput_(
                            work,
                            (bxst - 1),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (nrhs))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(rwork, (nrwork - 1), w32_n, &w32_, &w32_o);
                        vput_(
                            iwork,
                            (iwk - 1),
                            i32::min(w34_n, i32::max(1, 3 * (nsize))),
                            &w34_,
                            &w34_o,
                        );
                    }
                    if (info != 0) {
                        {
                            return Ok((rank, info));
                        }
                    }
                }
                st = (i + 1);
            }
            i += st_;
        }
    }
    tol = (rcnd
        * (d[{
            let r_ = idamax(n, d, 1);
            r_
        }])
        .abs());
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((d[i]).abs() <= tol) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let a0_ = (((bx + i) - 1) - 1).max(0) as usize;
                        zlaset(
                            None,
                            1,
                            nrhs,
                            czero,
                            czero,
                            &mut MatMut::new(
                                &mut work.get_data_mut()[a0_..],
                                (w2_ld) as usize,
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                            ),
                            n,
                        );
                    }
                }
            } else {
                rank = (rank + 1);
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (((bx + i) - 1) - 1)).max(1) + (n).max(1) - 1)
                            / (n).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((bx + i) - 1) - 1).max(0) as usize,
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                        );
                        zlascl(
                            MatrixType::General,
                            0,
                            0,
                            d[i],
                            one,
                            1,
                            nrhs,
                            &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        )?;
                    }
                    info = 0;
                }
            }
            d[i] = (d[i]).abs();
            i += st_;
        }
    }
    icmpq2 = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsub, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            st = iwork[i];
            st1 = (st - 1);
            nsize = iwork[((sizei + i) - 1)];
            bxst = (bx + st1);
            if (nsize == 1) {
                {
                    let w2_ = swin(work, (bxst - 1), nrhs, n);
                    let w4_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                    let mut w4_ =
                        swin(b, (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)), nrhs, ldb);
                    let w4_o = w4_.clone();
                    zcopy(nrhs, &w2_, i32::signum(n), &mut w4_, i32::signum(ldb));
                    sput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        nrhs,
                        ldb,
                        &w4_,
                        &w4_o,
                    );
                }
            } else if (nsize <= smlsiz) {
                j = ((bxst - n) - 1);
                jreal = (irwb - 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        j = (j + n);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nsize, 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                rwork[jreal] = (work[(j + jrow)]).real_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        rwork,
                        ((vt + st1) - 1),
                        w2_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((nsize), (nsize))),
                        ),
                    );
                    let w4_ld = (nsize).max(1);
                    let w4_ = mwin(
                        rwork,
                        (irwb - 1),
                        w4_ld,
                        i32::min(
                            ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                            i32::max(1, i32::max((nrhs), (nsize))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (nsize).max(1),
                        (((rwork.len() as i32 - (irwrb - 1)).max(1) + (nsize).max(1) - 1)
                            / (nsize).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        rwork,
                        (irwrb - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                    );
                    let w6_o = w6_.clone();
                    dgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        nsize,
                        nrhs,
                        nsize,
                        one,
                        &w2_,
                        n,
                        &w4_,
                        nsize,
                        zero,
                        &mut w6_,
                        nsize,
                    )?;
                    mput_(
                        rwork,
                        (irwrb - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                        &w6_,
                        &w6_o,
                    );
                }
                j = ((bxst - n) - 1);
                jimag = (irwb - 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        j = (j + n);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nsize, 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jimag = (jimag + 1);
                                rwork[jimag] = (work[(j + jrow)]).imag_part();
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        rwork,
                        ((vt + st1) - 1),
                        w2_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((nsize), (nsize))),
                        ),
                    );
                    let w4_ld = (nsize).max(1);
                    let w4_ = mwin(
                        rwork,
                        (irwb - 1),
                        w4_ld,
                        i32::min(
                            ((rwork.len() as i32 - (irwb - 1)).max(1) + w4_ld - 1) / w4_ld,
                            i32::max(1, i32::max((nrhs), (nsize))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (nsize).max(1),
                        (((rwork.len() as i32 - (irwib - 1)).max(1) + (nsize).max(1) - 1)
                            / (nsize).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        rwork,
                        (irwib - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                    );
                    let w6_o = w6_.clone();
                    dgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        nsize,
                        nrhs,
                        nsize,
                        one,
                        &w2_,
                        n,
                        &w4_,
                        nsize,
                        zero,
                        &mut w6_,
                        nsize,
                    )?;
                    mput_(
                        rwork,
                        (irwib - 1),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (nrhs))),
                        &w6_,
                        &w6_o,
                    );
                }
                jreal = (irwrb - 1);
                jimag = (irwib - 1);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    jcol = lo_;
                    while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (st, ((st + nsize) - 1), 1);
                            jrow = lo_;
                            while (st_ > 0 && jrow <= hi_) || (st_ < 0 && jrow >= hi_) {
                                jreal = (jreal + 1);
                                jimag = (jimag + 1);
                                b[(jrow, jcol)] = T::new(rwork[jreal], rwork[jimag]);
                                jrow += st_;
                            }
                        }
                        jcol += st_;
                    }
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - (bxst - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ =
                        mwin(work, (bxst - 1), w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((b.len() as i32 - (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                            .max(1)
                            + (ldb).max(1)
                            - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (n).max(1);
                    let w6_ = mwin(
                        rwork,
                        ((u + st1) - 1),
                        w6_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((u + st1) - 1)).max(1) + w6_ld - 1) / w6_ld,
                            i32::max(1, (smlsiz)),
                        ),
                    );
                    let w8_ld = (n).max(1);
                    let w8_ = mwin(
                        rwork,
                        ((vt + st1) - 1),
                        w8_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((vt + st1) - 1)).max(1) + w8_ld - 1) / w8_ld,
                            i32::max(1, (smlsiz) + 1),
                        ),
                    );
                    let w10_ = vwin(
                        iwork,
                        ((k + st1) - 1),
                        i32::min(iwork.len() as i32 - ((k + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w12_ld = (n).max(1);
                    let w12_ = mwin(
                        rwork,
                        ((difl + st1) - 1),
                        w12_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((difl + st1) - 1)).max(1) + w12_ld - 1)
                                / w12_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w14_ld = (n).max(1);
                    let w14_ = mwin(
                        rwork,
                        ((difr + st1) - 1),
                        w14_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((difr + st1) - 1)).max(1) + w14_ld - 1)
                                / w14_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w16_ld = (n).max(1);
                    let w16_ = mwin(
                        rwork,
                        ((z + st1) - 1),
                        w16_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((z + st1) - 1)).max(1) + w16_ld - 1) / w16_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w18_ld = (n).max(1);
                    let w18_ = mwin(
                        rwork,
                        ((poles + st1) - 1),
                        w18_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((poles + st1) - 1)).max(1) + w18_ld - 1)
                                / w18_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w20_ = vwin(
                        iwork,
                        ((givptr + st1) - 1),
                        i32::min(
                            iwork.len() as i32 - ((givptr + st1) - 1),
                            i32::max(1, (nsize)),
                        ),
                    );
                    let w22_ld = (n).max(1);
                    let w22_ = mwin(
                        iwork,
                        ((givcol + st1) - 1),
                        w22_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((givcol + st1) - 1)).max(1) + w22_ld - 1)
                                / w22_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w24_ld = (n).max(1);
                    let w24_ = mwin(
                        iwork,
                        ((perm + st1) - 1),
                        w24_ld,
                        i32::min(
                            ((iwork.len() as i32 - ((perm + st1) - 1)).max(1) + w24_ld - 1)
                                / w24_ld,
                            i32::max(1, (nlvl)),
                        ),
                    );
                    let w26_ld = (n).max(1);
                    let w26_ = mwin(
                        rwork,
                        ((givnum + st1) - 1),
                        w26_ld,
                        i32::min(
                            ((rwork.len() as i32 - ((givnum + st1) - 1)).max(1) + w26_ld - 1)
                                / w26_ld,
                            i32::max(1, 2 * (nlvl)),
                        ),
                    );
                    let w28_ = vwin(
                        rwork,
                        ((c + st1) - 1),
                        i32::min(rwork.len() as i32 - ((c + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w30_ = vwin(
                        rwork,
                        ((s + st1) - 1),
                        i32::min(rwork.len() as i32 - ((s + st1) - 1), i32::max(1, (nsize))),
                    );
                    let w32_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                    let mut w32_ = vwin(rwork, (nrwork - 1), w32_n);
                    let w32_o = w32_.clone();
                    let w34_n = (3 * (nsize)).max(1);
                    let mut w34_ =
                        vwin(iwork, (iwk - 1), i32::min(w34_n, i32::max(1, 3 * (nsize))));
                    let w34_o = w34_.clone();
                    zlalsa(
                        icmpq2, smlsiz, nsize, nrhs, &mut w2_, n, &mut w4_, ldb, &w6_, n, &w8_,
                        &w10_, &w12_, &w14_, &w16_, &w18_, &w20_, &w22_, n, &w24_, &w26_, &w28_,
                        &w30_, &mut w32_, &mut w34_,
                    )?;
                    info = 0;
                    mput_(
                        work,
                        (bxst - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                    mput_(
                        b,
                        (st - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(rwork, (nrwork - 1), w32_n, &w32_, &w32_o);
                    vput_(
                        iwork,
                        (iwk - 1),
                        i32::min(w34_n, i32::max(1, 3 * (nsize))),
                        &w34_,
                        &w34_o,
                    );
                }
                if (info != 0) {
                    {
                        return Ok((rank, info));
                    }
                }
            }
            i += st_;
        }
    }
    {
        let (w2_ld, w2_c) = (
            (n).max(1),
            (((d.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
        );

        {
            let (o0_, l0_, c0_) = (
                (0).max(0) as usize,
                (w2_ld) as usize,
                (i32::min(w2_c, i32::max(1, (1)))) as usize,
            );
            dlascl(
                MatrixType::General,
                0,
                0,
                one,
                orgnrm,
                n,
                1,
                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                n,
            )?;
        }
        info = 0;
    }
    {
        dlasrt(SortOrder::Decreasing, n, d)?;
        info = 0;
    }
    {
        zlascl(MatrixType::General, 0, 0, orgnrm, one, n, nrhs, b, ldb)?;
        info = 0;
    }
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}
