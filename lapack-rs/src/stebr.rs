//! Values-only boundary-row divide and conquer: `stebr` and its `*_br` helpers.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stebr` computes all eigenvalues of a symmetric tridiagonal matrix with a values-only divide-and-conquer method that propagates just the first and last boundary rows of each local eigenvector block (STEBR = Symmetric Tridiagonal Eigenvalues, Boundary-Row). Unlike `stedc` with `compz = N` it does not keep full secular eigenvector blocks across merge levels. Problems of order up to the `ilaenv` small-problem size use `sterf`; larger ones are scaled, split at negligible off-diagonals and solved by `laed0_br`.
//!
//! The `*_br` routines are its building blocks and mirror the `laed*` family: `steqr_boundary_br` (leaf solve returning the boundary rows), `laed4_br` (one secular root with the shifted representation), `laed9_br` (all roots and their boundary rows), `laed7_br` (one merge: deflate with [`crate::laed8_br`], solve, update), `laed0_merge_pair` (locate and perform one merge of the tree) and `laed0_br` (the driver).
//!
//! # Arguments
//! - `n`, `d`, `e`: the order, diagonal and off-diagonal of `T`; `d` is overwritten by the eigenvalues in ascending order and `e` is destroyed.
//! - `work`, `iwork`: workspaces of length at least the values returned by `stebr_work_size` (`1` and `1` for `n` up to the small-problem size, else `max(16n, 2n + smlsiz^2 + 2 smlsiz - 2)` and `7n`).
//!
//! # Errors
//! Validates `n` (1) and the workspace lengths.
//!
//! # Returns
//! `Ok(info)`: `0` on success, `> 0` if the algorithm failed to converge (the reference `INFO`).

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

use crate::blas::copy::{dcopy, scopy};
use crate::blas::lsame::lsame;
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, rview, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::laed4::{dlaed4, slaed4};
use crate::laed8_br::{dlaed8_br, slaed8_br};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lamrg::{dlamrg, slamrg};
use crate::lanst::{dlanst, slanst};
use crate::lascl::{dlascl, slascl};
use crate::lasrt::{dlasrt, slasrt};
use crate::options::*;
use crate::roundup_lwork::sroundup_lwork;
use crate::steqr::{dsteqr, ssteqr};
use crate::sterf::{dsterf, ssterf};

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

/// Real Single Precision implementation of `ssteqr_boundary_br`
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
pub fn ssteqr_boundary_br(
    n: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut blo: &mut Fa<f32>,
    mut bhi: &mut Fa<f32>,
    mut q: &mut Fa<f32>,
    ldq: i32,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut j: i32 = 0;
    {
        let (w2_ld, w2_c) = (
            (ldq).max(1),
            (((q.len() as i32 - 0).max(1) + (ldq).max(1) - 1) / (ldq).max(1)).max(1),
        );
        let mut w2_ = mwin(q, 0, w2_ld, i32::min(w2_c, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        let r_ = ssteqr(Compz::Identity, n, d, e, &mut w2_, ldq, &mut w4_)?;
        info = r_;
        mput_(q, 0, w2_ld, i32::min(w2_c, i32::max(1, (n))), &w2_, &w2_o);
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if (info != 0) {
        {
            return Ok(info);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            blo[j] = q[(1 + ((j - 1) * ldq))];
            bhi[j] = q[(n + ((j - 1) * ldq))];

            j += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dsteqr_boundary_br`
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
pub fn dsteqr_boundary_br(
    n: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut blo: &mut Fa<f64>,
    mut bhi: &mut Fa<f64>,
    mut q: &mut Fa<f64>,
    ldq: i32,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut j: i32 = 0;
    {
        let (w2_ld, w2_c) = (
            (ldq).max(1),
            (((q.len() as i32 - 0).max(1) + (ldq).max(1) - 1) / (ldq).max(1)).max(1),
        );
        let mut w2_ = mwin(q, 0, w2_ld, i32::min(w2_c, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, w4_n);
        let w4_o = w4_.clone();
        let r_ = dsteqr(Compz::Identity, n, d, e, &mut w2_, ldq, &mut w4_)?;
        info = r_;
        mput_(q, 0, w2_ld, i32::min(w2_c, i32::max(1, (n))), &w2_, &w2_o);
        vput_(work, 0, w4_n, &w4_, &w4_o);
    }
    if (info != 0) {
        {
            return Ok(info);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            blo[j] = q[(1 + ((j - 1) * ldq))];
            bhi[j] = q[(n + ((j - 1) * ldq))];

            j += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Single Precision implementation of `slaed4_br`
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
pub fn slaed4_br(
    n: i32,
    i: i32,
    d: &Fa<f32>,
    z: &Fa<f32>,
    mut delta: &mut Fa<f32>,
    rho: f32,
) -> Result<(f32, i32, f32, f32, f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut org: i32 = 0;
    let mut dlam: f32 = zero;
    let mut near1: f32 = zero;
    let mut near2: f32 = zero;
    let mut tau: f32 = zero;
    let mut mid: f32 = zero;
    info = 0;
    org = 1;
    tau = zero;
    near1 = zero;
    near2 = zero;
    if (n < 1) {
        info = -(1);
    } else if ((i < 1) || (i > n)) {
        info = -(2);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    {
        let r_ = slaed4(n, i, d, z, delta, rho, &mut dlam);
        info = r_;
    }
    if (info != 0) {
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    if (n == 1) {
        org = 1;
        tau = (dlam - d[1_i32]);
        near1 = delta[1_i32];
        near2 = zero;
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    if (n == 2) {
        org = 1;
        tau = (dlam - d[1_i32]);
        near1 = delta[1_i32];
        near2 = delta[2_i32];
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    if (i == n) {
        org = n;
    } else {
        mid = (lit(0.5) * (d[i] + d[(i + 1)]));
        if (dlam < mid) {
            org = i;
        } else {
            org = (i + 1);
        }
    }
    tau = -(delta[org]);
    if (i == n) {
        near1 = delta[(n - 1)];
        near2 = delta[n];
    } else {
        near1 = delta[i];
        near2 = delta[(i + 1)];
    }
    {
        return Ok((dlam, org, tau, near1, near2, info));
    }

    Ok((dlam, org, tau, near1, near2, info))
}

/// Real Double Precision implementation of `dlaed4_br`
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
pub fn dlaed4_br(
    n: i32,
    i: i32,
    d: &Fa<f64>,
    z: &Fa<f64>,
    mut delta: &mut Fa<f64>,
    rho: f64,
) -> Result<(f64, i32, f64, f64, f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut org: i32 = 0;
    let mut dlam: f64 = zero;
    let mut near1: f64 = zero;
    let mut near2: f64 = zero;
    let mut tau: f64 = zero;
    let mut mid: f64 = zero;
    info = 0;
    org = 1;
    tau = zero;
    near1 = zero;
    near2 = zero;
    if (n < 1) {
        info = -(1);
    } else if ((i < 1) || (i > n)) {
        info = -(2);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    {
        let r_ = dlaed4(n, i, d, z, delta, rho, &mut dlam);
        info = r_;
    }
    if (info != 0) {
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    if (n == 1) {
        org = 1;
        tau = (dlam - d[1_i32]);
        near1 = delta[1_i32];
        near2 = zero;
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    if (n == 2) {
        org = 1;
        tau = (dlam - d[1_i32]);
        near1 = delta[1_i32];
        near2 = delta[2_i32];
        {
            return Ok((dlam, org, tau, near1, near2, info));
        }
    }
    if (i == n) {
        org = n;
    } else {
        mid = (lit(0.5) * (d[i] + d[(i + 1)]));
        if (dlam < mid) {
            org = i;
        } else {
            org = (i + 1);
        }
    }
    tau = -(delta[org]);
    if (i == n) {
        near1 = delta[(n - 1)];
        near2 = delta[n];
    } else {
        near1 = delta[i];
        near2 = delta[(i + 1)];
    }
    {
        return Ok((dlam, org, tau, near1, near2, info));
    }

    Ok((dlam, org, tau, near1, near2, info))
}

/// Real Single Precision implementation of `slaed9_br`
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
pub fn slaed9_br(
    k: i32,
    nbr: i32,
    mut d: &mut Fa<f32>,
    qin: &Fa<f32>,
    ldqin: i32,
    mut qout: &mut Fa<f32>,
    ldqout: i32,
    rho: f32,
    dlambda: &Fa<f32>,
    mut w: &mut Fa<f32>,
    mut delta: &mut Fa<f32>,
    mut wprod: &mut Fa<f32>,
    mut wsgn: &mut Fa<f32>,
    mut tau: &mut Fa<f32>,
    mut near: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut iorg: i32 = 0;
    let mut j: i32 = 0;
    let mut n1: i32 = 0;
    let mut n2: i32 = 0;
    let mut r_: i32 = 0;
    let mut acc1: f32 = zero;
    let mut acc2: f32 = zero;
    let mut dlt: f32 = zero;
    let mut rowsum: f32 = zero;
    let mut temp: f32 = zero;
    info = 0;
    if (k < 0) {
        info = -(1);
    } else if (nbr < 0) {
        info = -(2);
    } else if (ldqin < imax(1, nbr)) {
        info = -(5);
    } else if (ldqout < imax(1, nbr)) {
        info = -(7);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    if (k == 0) {
        {
            return Ok(info);
        }
    }
    'l170: {
        if (nbr == 0) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let mut t1_ = d[j];
                        let r_ = slaed4(k, j, dlambda, w, delta, rho, &mut t1_);
                        info = r_;
                        d[j] = t1_;
                    }
                    if (info != 0) {
                        break 'l170;
                    }

                    j += st_;
                }
            }
            break 'l170;
        }
        if ((k == 1) || (k == 2)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let mut t1_ = d[j];
                        let r_ = slaed4(k, j, dlambda, w, delta, rho, &mut t1_);
                        info = r_;
                        d[j] = t1_;
                    }
                    if (info != 0) {
                        break 'l170;
                    }
                    if (nbr == 2) {
                        acc1 = zero;
                        acc2 = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                acc1 = (acc1 + (qin[(1_i32, i)] * delta[i]));
                                acc2 = (acc2 + (qin[(2_i32, i)] * delta[i]));

                                i += st_;
                            }
                        }
                        qout[(1_i32, j)] = acc1;
                        qout[(2_i32, j)] = acc2;
                    } else {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                            r_ = lo_;
                            while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                                rowsum = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        rowsum = (rowsum + (qin[(r_, i)] * delta[i]));

                                        i += st_;
                                    }
                                }
                                qout[(r_, j)] = rowsum;

                                r_ += st_;
                            }
                        }
                    }

                    j += st_;
                }
            }
            break 'l170;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                wsgn[i] = w[i];

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                wprod[i] = one;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let t_ = slaed4_br(k, j, dlambda, wsgn, delta, rho)?;
                    d[j] = t_.0;
                    iorg = t_.1;
                    tau[j] = t_.2;
                    near[(1_i32, j)] = t_.3;
                    near[(2_i32, j)] = t_.4;
                    info = t_.5;
                }
                if (info != 0) {
                    break 'l170;
                }
                wprod[j] = (wprod[j] * delta[j]);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        wprod[i] = (wprod[i] * (delta[i] / (dlambda[i] - dlambda[j])));

                        i += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        wprod[i] = (wprod[i] * (delta[i] / (dlambda[i] - dlambda[j])));

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                w[i] = fsign((-(wprod[i])).sqrt(), wsgn[i]);

                i += st_;
            }
        }
        if (nbr == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (j == k) {
                        iorg = k;
                        n1 = (k - 1);
                        n2 = k;
                    } else if (tau[j] >= zero) {
                        iorg = j;
                        n1 = j;
                        n2 = (j + 1);
                    } else {
                        iorg = (j + 1);
                        n1 = j;
                        n2 = (j + 1);
                    }
                    temp = zero;
                    acc1 = zero;
                    acc2 = zero;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n1 - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            dlt = (w[i] / ((dlambda[i] - dlambda[iorg]) - tau[j]));
                            temp = (temp + (dlt * dlt));
                            acc1 = (acc1 + (qin[(1_i32, i)] * dlt));
                            acc2 = (acc2 + (qin[(2_i32, i)] * dlt));

                            i += st_;
                        }
                    }
                    dlt = (w[n1] / near[(1_i32, j)]);
                    temp = (temp + (dlt * dlt));
                    acc1 = (acc1 + (qin[(1_i32, n1)] * dlt));
                    acc2 = (acc2 + (qin[(2_i32, n1)] * dlt));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n1 + 1), (n2 - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            dlt = (w[i] / ((dlambda[i] - dlambda[iorg]) - tau[j]));
                            temp = (temp + (dlt * dlt));
                            acc1 = (acc1 + (qin[(1_i32, i)] * dlt));
                            acc2 = (acc2 + (qin[(2_i32, i)] * dlt));

                            i += st_;
                        }
                    }
                    dlt = (w[n2] / near[(2_i32, j)]);
                    temp = (temp + (dlt * dlt));
                    acc1 = (acc1 + (qin[(1_i32, n2)] * dlt));
                    acc2 = (acc2 + (qin[(2_i32, n2)] * dlt));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n2 + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            dlt = (w[i] / ((dlambda[i] - dlambda[iorg]) - tau[j]));
                            temp = (temp + (dlt * dlt));
                            acc1 = (acc1 + (qin[(1_i32, i)] * dlt));
                            acc2 = (acc2 + (qin[(2_i32, i)] * dlt));

                            i += st_;
                        }
                    }
                    temp = (temp).sqrt();
                    qout[(1_i32, j)] = (acc1 / temp);
                    qout[(2_i32, j)] = (acc2 / temp);

                    j += st_;
                }
            }
            break 'l170;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (j == k) {
                    iorg = k;
                } else if (tau[j] >= zero) {
                    iorg = j;
                } else {
                    iorg = (j + 1);
                }
                temp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                    r_ = lo_;
                    while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                        qout[(r_, j)] = zero;

                        r_ += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        dlt = ((dlambda[i] - dlambda[iorg]) - tau[j]);
                        if (j == k) {
                            if (i == (k - 1)) {
                                dlt = near[(1_i32, j)];
                            }
                            if (i == k) {
                                dlt = near[(2_i32, j)];
                            }
                        } else {
                            if (i == j) {
                                dlt = near[(1_i32, j)];
                            }
                            if (i == (j + 1)) {
                                dlt = near[(2_i32, j)];
                            }
                        }
                        dlt = (w[i] / dlt);
                        temp = (temp + (dlt * dlt));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                            r_ = lo_;
                            while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                                qout[(r_, j)] = (qout[(r_, j)] + (qin[(r_, i)] * dlt));

                                r_ += st_;
                            }
                        }

                        i += st_;
                    }
                }
                temp = (temp).sqrt();
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                    r_ = lo_;
                    while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                        qout[(r_, j)] = (qout[(r_, j)] / temp);

                        r_ += st_;
                    }
                }

                j += st_;
            }
        }
    }

    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlaed9_br`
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
pub fn dlaed9_br(
    k: i32,
    nbr: i32,
    mut d: &mut Fa<f64>,
    qin: &Fa<f64>,
    ldqin: i32,
    mut qout: &mut Fa<f64>,
    ldqout: i32,
    rho: f64,
    dlambda: &Fa<f64>,
    mut w: &mut Fa<f64>,
    mut delta: &mut Fa<f64>,
    mut wprod: &mut Fa<f64>,
    mut wsgn: &mut Fa<f64>,
    mut tau: &mut Fa<f64>,
    mut near: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut iorg: i32 = 0;
    let mut j: i32 = 0;
    let mut n1: i32 = 0;
    let mut n2: i32 = 0;
    let mut r_: i32 = 0;
    let mut acc1: f64 = zero;
    let mut acc2: f64 = zero;
    let mut dlt: f64 = zero;
    let mut rowsum: f64 = zero;
    let mut temp: f64 = zero;
    info = 0;
    if (k < 0) {
        info = -(1);
    } else if (nbr < 0) {
        info = -(2);
    } else if (ldqin < imax(1, nbr)) {
        info = -(5);
    } else if (ldqout < imax(1, nbr)) {
        info = -(7);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    if (k == 0) {
        {
            return Ok(info);
        }
    }
    'l170: {
        if (nbr == 0) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let mut t1_ = d[j];
                        let r_ = dlaed4(k, j, dlambda, w, delta, rho, &mut t1_);
                        info = r_;
                        d[j] = t1_;
                    }
                    if (info != 0) {
                        break 'l170;
                    }

                    j += st_;
                }
            }
            break 'l170;
        }
        if ((k == 1) || (k == 2)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let mut t1_ = d[j];
                        let r_ = dlaed4(k, j, dlambda, w, delta, rho, &mut t1_);
                        info = r_;
                        d[j] = t1_;
                    }
                    if (info != 0) {
                        break 'l170;
                    }
                    if (nbr == 2) {
                        acc1 = zero;
                        acc2 = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                acc1 = (acc1 + (qin[(1_i32, i)] * delta[i]));
                                acc2 = (acc2 + (qin[(2_i32, i)] * delta[i]));

                                i += st_;
                            }
                        }
                        qout[(1_i32, j)] = acc1;
                        qout[(2_i32, j)] = acc2;
                    } else {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                            r_ = lo_;
                            while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                                rowsum = zero;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        rowsum = (rowsum + (qin[(r_, i)] * delta[i]));

                                        i += st_;
                                    }
                                }
                                qout[(r_, j)] = rowsum;

                                r_ += st_;
                            }
                        }
                    }

                    j += st_;
                }
            }
            break 'l170;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                wsgn[i] = w[i];

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                wprod[i] = one;

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let t_ = dlaed4_br(k, j, dlambda, wsgn, delta, rho)?;
                    d[j] = t_.0;
                    iorg = t_.1;
                    tau[j] = t_.2;
                    near[(1_i32, j)] = t_.3;
                    near[(2_i32, j)] = t_.4;
                    info = t_.5;
                }
                if (info != 0) {
                    break 'l170;
                }
                wprod[j] = (wprod[j] * delta[j]);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        wprod[i] = (wprod[i] * (delta[i] / (dlambda[i] - dlambda[j])));

                        i += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        wprod[i] = (wprod[i] * (delta[i] / (dlambda[i] - dlambda[j])));

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                w[i] = fsign((-(wprod[i])).sqrt(), wsgn[i]);

                i += st_;
            }
        }
        if (nbr == 2) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (j == k) {
                        iorg = k;
                        n1 = (k - 1);
                        n2 = k;
                    } else if (tau[j] >= zero) {
                        iorg = j;
                        n1 = j;
                        n2 = (j + 1);
                    } else {
                        iorg = (j + 1);
                        n1 = j;
                        n2 = (j + 1);
                    }
                    temp = zero;
                    acc1 = zero;
                    acc2 = zero;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n1 - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            dlt = (w[i] / ((dlambda[i] - dlambda[iorg]) - tau[j]));
                            temp = (temp + (dlt * dlt));
                            acc1 = (acc1 + (qin[(1_i32, i)] * dlt));
                            acc2 = (acc2 + (qin[(2_i32, i)] * dlt));

                            i += st_;
                        }
                    }
                    dlt = (w[n1] / near[(1_i32, j)]);
                    temp = (temp + (dlt * dlt));
                    acc1 = (acc1 + (qin[(1_i32, n1)] * dlt));
                    acc2 = (acc2 + (qin[(2_i32, n1)] * dlt));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n1 + 1), (n2 - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            dlt = (w[i] / ((dlambda[i] - dlambda[iorg]) - tau[j]));
                            temp = (temp + (dlt * dlt));
                            acc1 = (acc1 + (qin[(1_i32, i)] * dlt));
                            acc2 = (acc2 + (qin[(2_i32, i)] * dlt));

                            i += st_;
                        }
                    }
                    dlt = (w[n2] / near[(2_i32, j)]);
                    temp = (temp + (dlt * dlt));
                    acc1 = (acc1 + (qin[(1_i32, n2)] * dlt));
                    acc2 = (acc2 + (qin[(2_i32, n2)] * dlt));
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n2 + 1), k, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            dlt = (w[i] / ((dlambda[i] - dlambda[iorg]) - tau[j]));
                            temp = (temp + (dlt * dlt));
                            acc1 = (acc1 + (qin[(1_i32, i)] * dlt));
                            acc2 = (acc2 + (qin[(2_i32, i)] * dlt));

                            i += st_;
                        }
                    }
                    temp = (temp).sqrt();
                    qout[(1_i32, j)] = (acc1 / temp);
                    qout[(2_i32, j)] = (acc2 / temp);

                    j += st_;
                }
            }
            break 'l170;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (j == k) {
                    iorg = k;
                } else if (tau[j] >= zero) {
                    iorg = j;
                } else {
                    iorg = (j + 1);
                }
                temp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                    r_ = lo_;
                    while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                        qout[(r_, j)] = zero;

                        r_ += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, k, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        dlt = ((dlambda[i] - dlambda[iorg]) - tau[j]);
                        if (j == k) {
                            if (i == (k - 1)) {
                                dlt = near[(1_i32, j)];
                            }
                            if (i == k) {
                                dlt = near[(2_i32, j)];
                            }
                        } else {
                            if (i == j) {
                                dlt = near[(1_i32, j)];
                            }
                            if (i == (j + 1)) {
                                dlt = near[(2_i32, j)];
                            }
                        }
                        dlt = (w[i] / dlt);
                        temp = (temp + (dlt * dlt));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                            r_ = lo_;
                            while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                                qout[(r_, j)] = (qout[(r_, j)] + (qin[(r_, i)] * dlt));

                                r_ += st_;
                            }
                        }

                        i += st_;
                    }
                }
                temp = (temp).sqrt();
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nbr, 1);
                    r_ = lo_;
                    while (st_ > 0 && r_ <= hi_) || (st_ < 0 && r_ >= hi_) {
                        qout[(r_, j)] = (qout[(r_, j)] / temp);

                        r_ += st_;
                    }
                }

                j += st_;
            }
        }
    }

    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Single Precision implementation of `slaed7_br`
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
pub fn slaed7_br(
    wantq: bool,
    n: i32,
    cutpnt: i32,
    mut d: &mut Fa<f32>,
    mut indxq: &mut Fa<i32>,
    rho_out: &mut f32,
    mut blo: &mut Fa<f32>,
    mut bhi: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
    kdefl_out: &mut i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut rho = *rho_out;
    let mut kdefl = *kdefl_out;
    let mut info: i32 = 0;
    let mut givptr: i32 = 0;
    let mut idlmda: i32 = 0;
    let mut igivcl: i32 = 0;
    let mut igivnm: i32 = 0;
    let mut i: i32 = 0;
    let mut iindx: i32 = 0;
    let mut iindxp: i32 = 0;
    let mut inear: i32 = 0;
    let mut iperm: i32 = 0;
    let mut iq: i32 = 0;
    let mut iq2: i32 = 0;
    let mut iscr: i32 = 0;
    let mut itau: i32 = 0;
    let mut iw: i32 = 0;
    let mut iwsgn: i32 = 0;
    let mut iz: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut n1: i32 = 0;
    let mut n2: i32 = 0;
    let mut nbr: i32 = 0;
    info = 0;
    kdefl = 0;
    if (n < 0) {
        info = -(1);
    } else if ((cutpnt < imin(1, n)) || (cutpnt > n)) {
        info = -(2);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *rho_out = rho;
            *kdefl_out = kdefl;
            return Ok(info);
        }
    }
    if (n == 0) {
        {
            *rho_out = rho;
            *kdefl_out = kdefl;
            return Ok(info);
        }
    }
    iz = 1;
    idlmda = (iz + n);
    iw = (idlmda + n);
    iq = (iw + n);
    iq2 = (iq + (2 * n));
    igivnm = (iq2 + (2 * n));
    iscr = (igivnm + (2 * n));
    iwsgn = (iscr + n);
    itau = (iwsgn + n);
    inear = (itau + n);
    iindxp = 1;
    iindx = (iindxp + n);
    iperm = (iindx + n);
    igivcl = (iperm + n);
    if wantq {
        nbr = 2;
    } else {
        nbr = 0;
    }
    if wantq {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, cutpnt, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = bhi[j];
                work[(iq + (2 * (j - 1)))] = blo[j];
                work[((iq + (2 * (j - 1))) + 1)] = zero;

                j += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((cutpnt + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = blo[j];
                work[(iq + (2 * (j - 1)))] = zero;
                work[((iq + (2 * (j - 1))) + 1)] = bhi[j];

                j += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, cutpnt, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = bhi[j];

                j += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((cutpnt + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = blo[j];

                j += st_;
            }
        }
    }
    {
        let (w2_ld, w2_c) = (
            (2).max(1),
            (((work.len() as i32 - (iq - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w2_ = mwin(work, (iq - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - (iz - 1)).max(1);
        let mut w4_ = vwin(work, (iz - 1), i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let w6_n = (work.len() as i32 - (idlmda - 1)).max(1);
        let mut w6_ = vwin(work, (idlmda - 1), i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        let (w8_ld, w8_c) = (
            (2).max(1),
            (((work.len() as i32 - (iq2 - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w8_ = mwin(work, (iq2 - 1), w8_ld, i32::min(w8_c, i32::max(1, (n))));
        let w8_o = w8_.clone();
        let w10_n = (work.len() as i32 - (iw - 1)).max(1);
        let mut w10_ = vwin(work, (iw - 1), i32::min(w10_n, i32::max(1, (n))));
        let w10_o = w10_.clone();
        let w12_n = (iwork.len() as i32 - (iperm - 1)).max(1);
        let mut w12_ = vwin(iwork, (iperm - 1), i32::min(w12_n, i32::max(1, (n))));
        let w12_o = w12_.clone();
        let (w14_ld, w14_c) = (
            (2).max(1),
            (((iwork.len() as i32 - (igivcl - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w14_ = mwin(
            iwork,
            (igivcl - 1),
            w14_ld,
            i32::min(w14_c, i32::max(1, (n))),
        );
        let w14_o = w14_.clone();
        let (w16_ld, w16_c) = (
            (2).max(1),
            (((work.len() as i32 - (igivnm - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w16_ = mwin(
            work,
            (igivnm - 1),
            w16_ld,
            i32::min(w16_c, i32::max(1, (n))),
        );
        let w16_o = w16_.clone();
        let w18_n = (iwork.len() as i32 - (iindxp - 1)).max(1);
        let mut w18_ = vwin(iwork, (iindxp - 1), i32::min(w18_n, i32::max(1, (n))));
        let w18_o = w18_.clone();
        let w20_n = (iwork.len() as i32 - (iindx - 1)).max(1);
        let mut w20_ = vwin(iwork, (iindx - 1), i32::min(w20_n, i32::max(1, (n))));
        let w20_o = w20_.clone();
        let t_ = slaed8_br(
            nbr,
            n,
            d,
            &mut w2_,
            2,
            indxq,
            &mut rho,
            cutpnt,
            &mut w4_,
            &mut w6_,
            &mut w8_,
            2,
            &mut w10_,
            &mut w12_,
            &mut givptr,
            &mut w14_,
            &mut w16_,
            &mut w18_,
            &mut w20_,
        )?;
        k = t_.0;
        info = t_.1;
        mput_(
            work,
            (iq - 1),
            w2_ld,
            i32::min(w2_c, i32::max(1, (n))),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (iz - 1),
            i32::min(w4_n, i32::max(1, (n))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (idlmda - 1),
            i32::min(w6_n, i32::max(1, (n))),
            &w6_,
            &w6_o,
        );
        mput_(
            work,
            (iq2 - 1),
            w8_ld,
            i32::min(w8_c, i32::max(1, (n))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (iw - 1),
            i32::min(w10_n, i32::max(1, (n))),
            &w10_,
            &w10_o,
        );
        vput_(
            iwork,
            (iperm - 1),
            i32::min(w12_n, i32::max(1, (n))),
            &w12_,
            &w12_o,
        );
        mput_(
            iwork,
            (igivcl - 1),
            w14_ld,
            i32::min(w14_c, i32::max(1, (n))),
            &w14_,
            &w14_o,
        );
        mput_(
            work,
            (igivnm - 1),
            w16_ld,
            i32::min(w16_c, i32::max(1, (n))),
            &w16_,
            &w16_o,
        );
        vput_(
            iwork,
            (iindxp - 1),
            i32::min(w18_n, i32::max(1, (n))),
            &w18_,
            &w18_o,
        );
        vput_(
            iwork,
            (iindx - 1),
            i32::min(w20_n, i32::max(1, (n))),
            &w20_,
            &w20_o,
        );
    }
    'l70: {
        if (info != 0) {
            break 'l70;
        }
        kdefl = k;
        if (k != 0) {
            {
                let w2_ld = (2).max(1);
                let w2_ = mwin(
                    work,
                    (iq2 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (iq2 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (k)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (2).max(1),
                    (((work.len() as i32 - (iq - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
                );
                let mut w4_ = mwin(work, (iq - 1), w4_ld, i32::min(w4_c, i32::max(1, (k))));
                let w4_o = w4_.clone();
                let w6_ = vwin(
                    work,
                    (idlmda - 1),
                    i32::min(work.len() as i32 - (idlmda - 1), i32::max(1, (k))),
                );
                let w8_n = (work.len() as i32 - (iw - 1)).max(1);
                let mut w8_ = vwin(work, (iw - 1), i32::min(w8_n, i32::max(1, (k))));
                let w8_o = w8_.clone();
                let w10_n = (work.len() as i32 - (iscr - 1)).max(1);
                let mut w10_ = vwin(work, (iscr - 1), i32::min(w10_n, i32::max(1, (k))));
                let w10_o = w10_.clone();
                let w12_n = (work.len() as i32 - (igivnm - 1)).max(1);
                let mut w12_ = vwin(work, (igivnm - 1), i32::min(w12_n, i32::max(1, (k))));
                let w12_o = w12_.clone();
                let w14_n = (work.len() as i32 - (iwsgn - 1)).max(1);
                let mut w14_ = vwin(work, (iwsgn - 1), i32::min(w14_n, i32::max(1, (k))));
                let w14_o = w14_.clone();
                let w16_n = (work.len() as i32 - (itau - 1)).max(1);
                let mut w16_ = vwin(work, (itau - 1), i32::min(w16_n, i32::max(1, (k))));
                let w16_o = w16_.clone();
                let (w18_ld, w18_c) = (
                    (2).max(1),
                    (((work.len() as i32 - (inear - 1)).max(1) + (2).max(1) - 1) / (2).max(1))
                        .max(1),
                );
                let mut w18_ = mwin(work, (inear - 1), w18_ld, i32::min(w18_c, i32::max(1, (k))));
                let w18_o = w18_.clone();
                let t_ = slaed9_br(
                    k, nbr, d, &w2_, 2, &mut w4_, 2, rho, &w6_, &mut w8_, &mut w10_, &mut w12_,
                    &mut w14_, &mut w16_, &mut w18_,
                )?;
                info = t_;
                mput_(
                    work,
                    (iq - 1),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (k))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (iw - 1),
                    i32::min(w8_n, i32::max(1, (k))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (iscr - 1),
                    i32::min(w10_n, i32::max(1, (k))),
                    &w10_,
                    &w10_o,
                );
                vput_(
                    work,
                    (igivnm - 1),
                    i32::min(w12_n, i32::max(1, (k))),
                    &w12_,
                    &w12_o,
                );
                vput_(
                    work,
                    (iwsgn - 1),
                    i32::min(w14_n, i32::max(1, (k))),
                    &w14_,
                    &w14_o,
                );
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w16_n, i32::max(1, (k))),
                    &w16_,
                    &w16_o,
                );
                mput_(
                    work,
                    (inear - 1),
                    w18_ld,
                    i32::min(w18_c, i32::max(1, (k))),
                    &w18_,
                    &w18_o,
                );
            }
            if (info != 0) {
                break 'l70;
            }
            n1 = k;
            n2 = (n - k);
            {
                slamrg(n1, n2, d, 1, -(1), indxq);
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    indxq[i] = i;

                    i += st_;
                }
            }
        }
        if wantq {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    blo[j] = work[(iq + (2 * (j - 1)))];
                    bhi[j] = work[((iq + (2 * (j - 1))) + 1)];

                    j += st_;
                }
            }
        }
    }

    {
        *rho_out = rho;
        *kdefl_out = kdefl;
        return Ok(info);
    }

    *rho_out = rho;
    *kdefl_out = kdefl;
    Ok(info)
}

/// Real Double Precision implementation of `dlaed7_br`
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
pub fn dlaed7_br(
    wantq: bool,
    n: i32,
    cutpnt: i32,
    mut d: &mut Fa<f64>,
    mut indxq: &mut Fa<i32>,
    rho_out: &mut f64,
    mut blo: &mut Fa<f64>,
    mut bhi: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
    kdefl_out: &mut i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut rho = *rho_out;
    let mut kdefl = *kdefl_out;
    let mut info: i32 = 0;
    let mut givptr: i32 = 0;
    let mut idlmda: i32 = 0;
    let mut igivcl: i32 = 0;
    let mut igivnm: i32 = 0;
    let mut i: i32 = 0;
    let mut iindx: i32 = 0;
    let mut iindxp: i32 = 0;
    let mut inear: i32 = 0;
    let mut iperm: i32 = 0;
    let mut iq: i32 = 0;
    let mut iq2: i32 = 0;
    let mut iscr: i32 = 0;
    let mut itau: i32 = 0;
    let mut iw: i32 = 0;
    let mut iwsgn: i32 = 0;
    let mut iz: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut n1: i32 = 0;
    let mut n2: i32 = 0;
    let mut nbr: i32 = 0;
    info = 0;
    kdefl = 0;
    if (n < 0) {
        info = -(1);
    } else if ((cutpnt < imin(1, n)) || (cutpnt > n)) {
        info = -(2);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *rho_out = rho;
            *kdefl_out = kdefl;
            return Ok(info);
        }
    }
    if (n == 0) {
        {
            *rho_out = rho;
            *kdefl_out = kdefl;
            return Ok(info);
        }
    }
    iz = 1;
    idlmda = (iz + n);
    iw = (idlmda + n);
    iq = (iw + n);
    iq2 = (iq + (2 * n));
    igivnm = (iq2 + (2 * n));
    iscr = (igivnm + (2 * n));
    iwsgn = (iscr + n);
    itau = (iwsgn + n);
    inear = (itau + n);
    iindxp = 1;
    iindx = (iindxp + n);
    iperm = (iindx + n);
    igivcl = (iperm + n);
    if wantq {
        nbr = 2;
    } else {
        nbr = 0;
    }
    if wantq {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, cutpnt, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = bhi[j];
                work[(iq + (2 * (j - 1)))] = blo[j];
                work[((iq + (2 * (j - 1))) + 1)] = zero;

                j += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((cutpnt + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = blo[j];
                work[(iq + (2 * (j - 1)))] = zero;
                work[((iq + (2 * (j - 1))) + 1)] = bhi[j];

                j += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, cutpnt, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = bhi[j];

                j += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((cutpnt + 1), n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                work[((iz + j) - 1)] = blo[j];

                j += st_;
            }
        }
    }
    {
        let (w2_ld, w2_c) = (
            (2).max(1),
            (((work.len() as i32 - (iq - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w2_ = mwin(work, (iq - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - (iz - 1)).max(1);
        let mut w4_ = vwin(work, (iz - 1), i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let w6_n = (work.len() as i32 - (idlmda - 1)).max(1);
        let mut w6_ = vwin(work, (idlmda - 1), i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        let (w8_ld, w8_c) = (
            (2).max(1),
            (((work.len() as i32 - (iq2 - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w8_ = mwin(work, (iq2 - 1), w8_ld, i32::min(w8_c, i32::max(1, (n))));
        let w8_o = w8_.clone();
        let w10_n = (work.len() as i32 - (iw - 1)).max(1);
        let mut w10_ = vwin(work, (iw - 1), i32::min(w10_n, i32::max(1, (n))));
        let w10_o = w10_.clone();
        let w12_n = (iwork.len() as i32 - (iperm - 1)).max(1);
        let mut w12_ = vwin(iwork, (iperm - 1), i32::min(w12_n, i32::max(1, (n))));
        let w12_o = w12_.clone();
        let (w14_ld, w14_c) = (
            (2).max(1),
            (((iwork.len() as i32 - (igivcl - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w14_ = mwin(
            iwork,
            (igivcl - 1),
            w14_ld,
            i32::min(w14_c, i32::max(1, (n))),
        );
        let w14_o = w14_.clone();
        let (w16_ld, w16_c) = (
            (2).max(1),
            (((work.len() as i32 - (igivnm - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
        );
        let mut w16_ = mwin(
            work,
            (igivnm - 1),
            w16_ld,
            i32::min(w16_c, i32::max(1, (n))),
        );
        let w16_o = w16_.clone();
        let w18_n = (iwork.len() as i32 - (iindxp - 1)).max(1);
        let mut w18_ = vwin(iwork, (iindxp - 1), i32::min(w18_n, i32::max(1, (n))));
        let w18_o = w18_.clone();
        let w20_n = (iwork.len() as i32 - (iindx - 1)).max(1);
        let mut w20_ = vwin(iwork, (iindx - 1), i32::min(w20_n, i32::max(1, (n))));
        let w20_o = w20_.clone();
        let t_ = dlaed8_br(
            nbr,
            n,
            d,
            &mut w2_,
            2,
            indxq,
            &mut rho,
            cutpnt,
            &mut w4_,
            &mut w6_,
            &mut w8_,
            2,
            &mut w10_,
            &mut w12_,
            &mut givptr,
            &mut w14_,
            &mut w16_,
            &mut w18_,
            &mut w20_,
        )?;
        k = t_.0;
        info = t_.1;
        mput_(
            work,
            (iq - 1),
            w2_ld,
            i32::min(w2_c, i32::max(1, (n))),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (iz - 1),
            i32::min(w4_n, i32::max(1, (n))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (idlmda - 1),
            i32::min(w6_n, i32::max(1, (n))),
            &w6_,
            &w6_o,
        );
        mput_(
            work,
            (iq2 - 1),
            w8_ld,
            i32::min(w8_c, i32::max(1, (n))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (iw - 1),
            i32::min(w10_n, i32::max(1, (n))),
            &w10_,
            &w10_o,
        );
        vput_(
            iwork,
            (iperm - 1),
            i32::min(w12_n, i32::max(1, (n))),
            &w12_,
            &w12_o,
        );
        mput_(
            iwork,
            (igivcl - 1),
            w14_ld,
            i32::min(w14_c, i32::max(1, (n))),
            &w14_,
            &w14_o,
        );
        mput_(
            work,
            (igivnm - 1),
            w16_ld,
            i32::min(w16_c, i32::max(1, (n))),
            &w16_,
            &w16_o,
        );
        vput_(
            iwork,
            (iindxp - 1),
            i32::min(w18_n, i32::max(1, (n))),
            &w18_,
            &w18_o,
        );
        vput_(
            iwork,
            (iindx - 1),
            i32::min(w20_n, i32::max(1, (n))),
            &w20_,
            &w20_o,
        );
    }
    'l70: {
        if (info != 0) {
            break 'l70;
        }
        kdefl = k;
        if (k != 0) {
            {
                let w2_ld = (2).max(1);
                let w2_ = mwin(
                    work,
                    (iq2 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (iq2 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (k)),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (2).max(1),
                    (((work.len() as i32 - (iq - 1)).max(1) + (2).max(1) - 1) / (2).max(1)).max(1),
                );
                let mut w4_ = mwin(work, (iq - 1), w4_ld, i32::min(w4_c, i32::max(1, (k))));
                let w4_o = w4_.clone();
                let w6_ = vwin(
                    work,
                    (idlmda - 1),
                    i32::min(work.len() as i32 - (idlmda - 1), i32::max(1, (k))),
                );
                let w8_n = (work.len() as i32 - (iw - 1)).max(1);
                let mut w8_ = vwin(work, (iw - 1), i32::min(w8_n, i32::max(1, (k))));
                let w8_o = w8_.clone();
                let w10_n = (work.len() as i32 - (iscr - 1)).max(1);
                let mut w10_ = vwin(work, (iscr - 1), i32::min(w10_n, i32::max(1, (k))));
                let w10_o = w10_.clone();
                let w12_n = (work.len() as i32 - (igivnm - 1)).max(1);
                let mut w12_ = vwin(work, (igivnm - 1), i32::min(w12_n, i32::max(1, (k))));
                let w12_o = w12_.clone();
                let w14_n = (work.len() as i32 - (iwsgn - 1)).max(1);
                let mut w14_ = vwin(work, (iwsgn - 1), i32::min(w14_n, i32::max(1, (k))));
                let w14_o = w14_.clone();
                let w16_n = (work.len() as i32 - (itau - 1)).max(1);
                let mut w16_ = vwin(work, (itau - 1), i32::min(w16_n, i32::max(1, (k))));
                let w16_o = w16_.clone();
                let (w18_ld, w18_c) = (
                    (2).max(1),
                    (((work.len() as i32 - (inear - 1)).max(1) + (2).max(1) - 1) / (2).max(1))
                        .max(1),
                );
                let mut w18_ = mwin(work, (inear - 1), w18_ld, i32::min(w18_c, i32::max(1, (k))));
                let w18_o = w18_.clone();
                let t_ = dlaed9_br(
                    k, nbr, d, &w2_, 2, &mut w4_, 2, rho, &w6_, &mut w8_, &mut w10_, &mut w12_,
                    &mut w14_, &mut w16_, &mut w18_,
                )?;
                info = t_;
                mput_(
                    work,
                    (iq - 1),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (k))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (iw - 1),
                    i32::min(w8_n, i32::max(1, (k))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (iscr - 1),
                    i32::min(w10_n, i32::max(1, (k))),
                    &w10_,
                    &w10_o,
                );
                vput_(
                    work,
                    (igivnm - 1),
                    i32::min(w12_n, i32::max(1, (k))),
                    &w12_,
                    &w12_o,
                );
                vput_(
                    work,
                    (iwsgn - 1),
                    i32::min(w14_n, i32::max(1, (k))),
                    &w14_,
                    &w14_o,
                );
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w16_n, i32::max(1, (k))),
                    &w16_,
                    &w16_o,
                );
                mput_(
                    work,
                    (inear - 1),
                    w18_ld,
                    i32::min(w18_c, i32::max(1, (k))),
                    &w18_,
                    &w18_o,
                );
            }
            if (info != 0) {
                break 'l70;
            }
            n1 = k;
            n2 = (n - k);
            {
                dlamrg(n1, n2, d, 1, -(1), indxq);
            }
        } else {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    indxq[i] = i;

                    i += st_;
                }
            }
        }
        if wantq {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    blo[j] = work[(iq + (2 * (j - 1)))];
                    bhi[j] = work[((iq + (2 * (j - 1))) + 1)];

                    j += st_;
                }
            }
        }
    }

    {
        *rho_out = rho;
        *kdefl_out = kdefl;
        return Ok(info);
    }

    *rho_out = rho;
    *kdefl_out = kdefl;
    Ok(info)
}

/// Real Single Precision implementation of `slaed0_merge_pair`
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
pub fn slaed0_merge_pair(
    merge: i32,
    nmerge: i32,
    mut iwork: &mut Fa<i32>,
    wantq: bool,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    iblo: i32,
    ibhi: i32,
    iscr: i32,
    iiwrk: i32,
    indxq: i32,
    wrkstr: i32,
) -> Result<(i32, i32, i32, i32, i32, i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut iwbase: i32 = 0;
    let mut kdefl: i32 = 0;
    let mut matsiz: i32 = 0;
    let mut msd2: i32 = 0;
    let mut right: i32 = 0;
    let mut submat: i32 = 0;
    let mut wrkbase: i32 = 0;
    let mut left: i32 = 0;
    left = ((2 * merge) - 1);
    right = (left + 1);
    if (merge == 1) {
        submat = 1;
        matsiz = iwork[right];
        msd2 = iwork[1_i32];
    } else {
        submat = (iwork[(left - 1)] + 1);
        matsiz = (iwork[right] - iwork[(left - 1)]);
        msd2 = (iwork[left] - iwork[(left - 1)]);
    }
    wrkbase = (iscr + (wrkstr * (submat - 1)));
    iwbase = (iiwrk + (5 * (submat - 1)));
    {
        let w2_n = (d.len() as i32 - (submat - 1)).max(1);
        let mut w2_ = vwin(d, (submat - 1), i32::min(w2_n, i32::max(1, (matsiz))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - (((indxq + submat) - 1) - 1)).max(1);
        let mut w4_ = vwin(
            iwork,
            (((indxq + submat) - 1) - 1),
            i32::min(w4_n, i32::max(1, (matsiz))),
        );
        let w4_o = w4_.clone();
        let mut t5_ = e[((submat + msd2) - 1)];
        let w7_n = (work.len() as i32 - (((iblo + submat) - 1) - 1)).max(1);
        let mut w7_ = vwin(
            work,
            (((iblo + submat) - 1) - 1),
            i32::min(w7_n, i32::max(1, (matsiz))),
        );
        let w7_o = w7_.clone();
        let w9_n = (work.len() as i32 - (((ibhi + submat) - 1) - 1)).max(1);
        let mut w9_ = vwin(
            work,
            (((ibhi + submat) - 1) - 1),
            i32::min(w9_n, i32::max(1, (matsiz))),
        );
        let w9_o = w9_.clone();
        let w11_n = (work.len() as i32 - (wrkbase - 1)).max(1);
        let mut w11_ = vwin(
            work,
            (wrkbase - 1),
            i32::min(w11_n, i32::max(1, 14 * (matsiz))),
        );
        let w11_o = w11_.clone();
        let w13_n = (iwork.len() as i32 - (iwbase - 1)).max(1);
        let mut w13_ = vwin(
            iwork,
            (iwbase - 1),
            i32::min(w13_n, i32::max(1, 5 * (matsiz))),
        );
        let w13_o = w13_.clone();
        let t_ = slaed7_br(
            wantq, matsiz, msd2, &mut w2_, &mut w4_, &mut t5_, &mut w7_, &mut w9_, &mut w11_,
            &mut w13_, &mut kdefl,
        )?;
        info = t_;
        vput_(
            d,
            (submat - 1),
            i32::min(w2_n, i32::max(1, (matsiz))),
            &w2_,
            &w2_o,
        );
        vput_(
            iwork,
            (((indxq + submat) - 1) - 1),
            i32::min(w4_n, i32::max(1, (matsiz))),
            &w4_,
            &w4_o,
        );
        e[((submat + msd2) - 1)] = t5_;
        vput_(
            work,
            (((iblo + submat) - 1) - 1),
            i32::min(w7_n, i32::max(1, (matsiz))),
            &w7_,
            &w7_o,
        );
        vput_(
            work,
            (((ibhi + submat) - 1) - 1),
            i32::min(w9_n, i32::max(1, (matsiz))),
            &w9_,
            &w9_o,
        );
        vput_(
            work,
            (wrkbase - 1),
            i32::min(w11_n, i32::max(1, 14 * (matsiz))),
            &w11_,
            &w11_o,
        );
        vput_(
            iwork,
            (iwbase - 1),
            i32::min(w13_n, i32::max(1, 5 * (matsiz))),
            &w13_,
            &w13_o,
        );
    }
    {
        return Ok((submat, matsiz, msd2, wrkbase, iwbase, kdefl, info));
    }

    Ok((submat, matsiz, msd2, wrkbase, iwbase, kdefl, info))
}

/// Real Double Precision implementation of `dlaed0_merge_pair`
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
pub fn dlaed0_merge_pair(
    merge: i32,
    nmerge: i32,
    mut iwork: &mut Fa<i32>,
    wantq: bool,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    iblo: i32,
    ibhi: i32,
    iscr: i32,
    iiwrk: i32,
    indxq: i32,
    wrkstr: i32,
) -> Result<(i32, i32, i32, i32, i32, i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut iwbase: i32 = 0;
    let mut kdefl: i32 = 0;
    let mut matsiz: i32 = 0;
    let mut msd2: i32 = 0;
    let mut right: i32 = 0;
    let mut submat: i32 = 0;
    let mut wrkbase: i32 = 0;
    let mut left: i32 = 0;
    left = ((2 * merge) - 1);
    right = (left + 1);
    if (merge == 1) {
        submat = 1;
        matsiz = iwork[right];
        msd2 = iwork[1_i32];
    } else {
        submat = (iwork[(left - 1)] + 1);
        matsiz = (iwork[right] - iwork[(left - 1)]);
        msd2 = (iwork[left] - iwork[(left - 1)]);
    }
    wrkbase = (iscr + (wrkstr * (submat - 1)));
    iwbase = (iiwrk + (5 * (submat - 1)));
    {
        let w2_n = (d.len() as i32 - (submat - 1)).max(1);
        let mut w2_ = vwin(d, (submat - 1), i32::min(w2_n, i32::max(1, (matsiz))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - (((indxq + submat) - 1) - 1)).max(1);
        let mut w4_ = vwin(
            iwork,
            (((indxq + submat) - 1) - 1),
            i32::min(w4_n, i32::max(1, (matsiz))),
        );
        let w4_o = w4_.clone();
        let mut t5_ = e[((submat + msd2) - 1)];
        let w7_n = (work.len() as i32 - (((iblo + submat) - 1) - 1)).max(1);
        let mut w7_ = vwin(
            work,
            (((iblo + submat) - 1) - 1),
            i32::min(w7_n, i32::max(1, (matsiz))),
        );
        let w7_o = w7_.clone();
        let w9_n = (work.len() as i32 - (((ibhi + submat) - 1) - 1)).max(1);
        let mut w9_ = vwin(
            work,
            (((ibhi + submat) - 1) - 1),
            i32::min(w9_n, i32::max(1, (matsiz))),
        );
        let w9_o = w9_.clone();
        let w11_n = (work.len() as i32 - (wrkbase - 1)).max(1);
        let mut w11_ = vwin(
            work,
            (wrkbase - 1),
            i32::min(w11_n, i32::max(1, 14 * (matsiz))),
        );
        let w11_o = w11_.clone();
        let w13_n = (iwork.len() as i32 - (iwbase - 1)).max(1);
        let mut w13_ = vwin(
            iwork,
            (iwbase - 1),
            i32::min(w13_n, i32::max(1, 5 * (matsiz))),
        );
        let w13_o = w13_.clone();
        let t_ = dlaed7_br(
            wantq, matsiz, msd2, &mut w2_, &mut w4_, &mut t5_, &mut w7_, &mut w9_, &mut w11_,
            &mut w13_, &mut kdefl,
        )?;
        info = t_;
        vput_(
            d,
            (submat - 1),
            i32::min(w2_n, i32::max(1, (matsiz))),
            &w2_,
            &w2_o,
        );
        vput_(
            iwork,
            (((indxq + submat) - 1) - 1),
            i32::min(w4_n, i32::max(1, (matsiz))),
            &w4_,
            &w4_o,
        );
        e[((submat + msd2) - 1)] = t5_;
        vput_(
            work,
            (((iblo + submat) - 1) - 1),
            i32::min(w7_n, i32::max(1, (matsiz))),
            &w7_,
            &w7_o,
        );
        vput_(
            work,
            (((ibhi + submat) - 1) - 1),
            i32::min(w9_n, i32::max(1, (matsiz))),
            &w9_,
            &w9_o,
        );
        vput_(
            work,
            (wrkbase - 1),
            i32::min(w11_n, i32::max(1, 14 * (matsiz))),
            &w11_,
            &w11_o,
        );
        vput_(
            iwork,
            (iwbase - 1),
            i32::min(w13_n, i32::max(1, 5 * (matsiz))),
            &w13_,
            &w13_o,
        );
    }
    {
        return Ok((submat, matsiz, msd2, wrkbase, iwbase, kdefl, info));
    }

    Ok((submat, matsiz, msd2, wrkbase, iwbase, kdefl, info))
}

/// Real Single Precision implementation of `slaed0_br`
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
pub fn slaed0_br(
    n: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut wantq: bool = false;
    let mut i: i32 = 0;
    let mut ibhi: i32 = 0;
    let mut iblo: i32 = 0;
    let mut iiwrk: i32 = 0;
    let mut indxq: i32 = 0;
    let mut infom: i32 = 0;
    let mut iscr: i32 = 0;
    let mut iwbase: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut kdefl: i32 = 0;
    let mut matsiz: i32 = 0;
    let mut merge: i32 = 0;
    let mut msd2: i32 = 0;
    let mut nmerge: i32 = 0;
    let mut qbase: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut smm1: i32 = 0;
    let mut spm1: i32 = 0;
    let mut submat: i32 = 0;
    let mut subpbs: i32 = 0;
    let mut wbase: i32 = 0;
    let mut wrkbase: i32 = 0;
    info = 0;
    if (n < 0) {
        info = -(1);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    smlsiz = ilaenv(9, "SLAED0", " ", 0, 0, 0, 0);
    iwork[1_i32] = n;
    subpbs = 1;
    'l10: loop {
        if (iwork[subpbs] > smlsiz) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (subpbs, 1, -(1));
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    iwork[(2 * j)] = ((iwork[j] + 1) / 2);
                    iwork[((2 * j) - 1)] = (iwork[j] / 2);

                    j += st_;
                }
            }
            subpbs = (2 * subpbs);
            continue 'l10;
        }
        break 'l10;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, subpbs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            iwork[j] = (iwork[j] + iwork[(j - 1)]);

            j += st_;
        }
    }
    spm1 = (subpbs - 1);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, spm1, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            submat = (iwork[i] + 1);
            smm1 = (submat - 1);
            d[smm1] = (d[smm1] - (e[smm1]).abs());
            d[submat] = (d[submat] - (e[smm1]).abs());

            i += st_;
        }
    }
    iblo = 1;
    ibhi = (iblo + n);
    iscr = (ibhi + n);
    indxq = (n + 1);
    iiwrk = (indxq + n);
    'l140: {
        'l130: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, subpbs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    qbase = iscr;
                    wbase = (qbase + (smlsiz * smlsiz));
                    if (i == 1) {
                        submat = 1;
                        matsiz = iwork[1_i32];
                    } else {
                        submat = (iwork[(i - 1)] + 1);
                        matsiz = (iwork[i] - iwork[(i - 1)]);
                    }
                    {
                        let w2_n = (d.len() as i32 - (submat - 1)).max(1);
                        let mut w2_ = vwin(d, (submat - 1), i32::min(w2_n, i32::max(1, (matsiz))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (submat - 1)).max(1);
                        let mut w4_ = vwin(e, (submat - 1), i32::min(w4_n, i32::max(1, (matsiz))));
                        let w4_o = w4_.clone();
                        let w6_n = (work.len() as i32 - (((iblo + submat) - 1) - 1)).max(1);
                        let mut w6_ = vwin(
                            work,
                            (((iblo + submat) - 1) - 1),
                            i32::min(w6_n, i32::max(1, (matsiz))),
                        );
                        let w6_o = w6_.clone();
                        let w8_n = (work.len() as i32 - (((ibhi + submat) - 1) - 1)).max(1);
                        let mut w8_ = vwin(
                            work,
                            (((ibhi + submat) - 1) - 1),
                            i32::min(w8_n, i32::max(1, (matsiz))),
                        );
                        let w8_o = w8_.clone();
                        let w10_n = (work.len() as i32 - (qbase - 1)).max(1);
                        let mut w10_ = vwin(
                            work,
                            (qbase - 1),
                            i32::min(w10_n, i32::max(1, (smlsiz) * (matsiz))),
                        );
                        let w10_o = w10_.clone();
                        let w12_n = (work.len() as i32 - (wbase - 1)).max(1);
                        let mut w12_ = vwin(
                            work,
                            (wbase - 1),
                            i32::min(w12_n, i32::max(1, 2 * (matsiz))),
                        );
                        let w12_o = w12_.clone();
                        let t_ = ssteqr_boundary_br(
                            matsiz, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_, smlsiz,
                            &mut w12_,
                        )?;
                        info = t_;
                        vput_(
                            d,
                            (submat - 1),
                            i32::min(w2_n, i32::max(1, (matsiz))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (submat - 1),
                            i32::min(w4_n, i32::max(1, (matsiz))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            (((iblo + submat) - 1) - 1),
                            i32::min(w6_n, i32::max(1, (matsiz))),
                            &w6_,
                            &w6_o,
                        );
                        vput_(
                            work,
                            (((ibhi + submat) - 1) - 1),
                            i32::min(w8_n, i32::max(1, (matsiz))),
                            &w8_,
                            &w8_o,
                        );
                        vput_(
                            work,
                            (qbase - 1),
                            i32::min(w10_n, i32::max(1, (smlsiz) * (matsiz))),
                            &w10_,
                            &w10_o,
                        );
                        vput_(
                            work,
                            (wbase - 1),
                            i32::min(w12_n, i32::max(1, 2 * (matsiz))),
                            &w12_,
                            &w12_o,
                        );
                    }
                    if (info != 0) {
                        break 'l130;
                    }
                    k = 1;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (submat, iwork[i], 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            iwork[((indxq + j) - 1)] = k;
                            k = (k + 1);

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            'l80: loop {
                if (subpbs > 1) {
                    wantq = (subpbs > 2);
                    nmerge = (subpbs / 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nmerge, 1);
                        merge = lo_;
                        while (st_ > 0 && merge <= hi_) || (st_ < 0 && merge >= hi_) {
                            {
                                let w2_n = (iwork.len() as i32 - 0).max(1);
                                let mut w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(w2_n, i32::max(1, i32::max(1, 7 * (n)))),
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (work.len() as i32 - 0).max(1);
                                let mut w4_ = vwin(
                                    work,
                                    0,
                                    i32::min(
                                        w4_n,
                                        i32::max(
                                            1,
                                            i32::max(
                                                16 * (n),
                                                2 * (n) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                            ),
                                        ),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                let t_ = slaed0_merge_pair(
                                    merge, nmerge, &mut w2_, wantq, d, e, &mut w4_, iblo, ibhi,
                                    iscr, iiwrk, indxq, 14,
                                )?;
                                submat = t_.0;
                                matsiz = t_.1;
                                msd2 = t_.2;
                                wrkbase = t_.3;
                                iwbase = t_.4;
                                kdefl = t_.5;
                                infom = t_.6;
                                vput_(
                                    iwork,
                                    0,
                                    i32::min(w2_n, i32::max(1, i32::max(1, 7 * (n)))),
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(
                                    work,
                                    0,
                                    i32::min(
                                        w4_n,
                                        i32::max(
                                            1,
                                            i32::max(
                                                16 * (n),
                                                2 * (n) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                            ),
                                        ),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            if (infom != 0) {
                                info = infom;
                                break 'l130;
                            }

                            merge += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nmerge, 1);
                        merge = lo_;
                        while (st_ > 0 && merge <= hi_) || (st_ < 0 && merge >= hi_) {
                            iwork[merge] = iwork[(2 * merge)];

                            merge += st_;
                        }
                    }
                    subpbs = (subpbs / 2);
                    continue 'l80;
                }
                break 'l80;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    j = iwork[((indxq + i) - 1)];
                    work[((iscr + i) - 1)] = d[j];

                    i += st_;
                }
            }
            {
                let ow2_ = (iscr - 1);

                scopy(n, &rview(work.get_data(), ow2_), 1, d, 1);
            }
            break 'l140;
        }

        info = ((((submat * (n + 1)) + submat) + matsiz) - 1);
    }

    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlaed0_br`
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
pub fn dlaed0_br(
    n: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut wantq: bool = false;
    let mut i: i32 = 0;
    let mut ibhi: i32 = 0;
    let mut iblo: i32 = 0;
    let mut iiwrk: i32 = 0;
    let mut indxq: i32 = 0;
    let mut infom: i32 = 0;
    let mut iscr: i32 = 0;
    let mut iwbase: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut kdefl: i32 = 0;
    let mut matsiz: i32 = 0;
    let mut merge: i32 = 0;
    let mut msd2: i32 = 0;
    let mut nmerge: i32 = 0;
    let mut qbase: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut smm1: i32 = 0;
    let mut spm1: i32 = 0;
    let mut submat: i32 = 0;
    let mut subpbs: i32 = 0;
    let mut wbase: i32 = 0;
    let mut wrkbase: i32 = 0;
    info = 0;
    if (n < 0) {
        info = -(1);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    smlsiz = ilaenv(9, "DLAED0", " ", 0, 0, 0, 0);
    iwork[1_i32] = n;
    subpbs = 1;
    'l10: loop {
        if (iwork[subpbs] > smlsiz) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (subpbs, 1, -(1));
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    iwork[(2 * j)] = ((iwork[j] + 1) / 2);
                    iwork[((2 * j) - 1)] = (iwork[j] / 2);

                    j += st_;
                }
            }
            subpbs = (2 * subpbs);
            continue 'l10;
        }
        break 'l10;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, subpbs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            iwork[j] = (iwork[j] + iwork[(j - 1)]);

            j += st_;
        }
    }
    spm1 = (subpbs - 1);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, spm1, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            submat = (iwork[i] + 1);
            smm1 = (submat - 1);
            d[smm1] = (d[smm1] - (e[smm1]).abs());
            d[submat] = (d[submat] - (e[smm1]).abs());

            i += st_;
        }
    }
    iblo = 1;
    ibhi = (iblo + n);
    iscr = (ibhi + n);
    indxq = (n + 1);
    iiwrk = (indxq + n);
    'l140: {
        'l130: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, subpbs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    qbase = iscr;
                    wbase = (qbase + (smlsiz * smlsiz));
                    if (i == 1) {
                        submat = 1;
                        matsiz = iwork[1_i32];
                    } else {
                        submat = (iwork[(i - 1)] + 1);
                        matsiz = (iwork[i] - iwork[(i - 1)]);
                    }
                    {
                        let w2_n = (d.len() as i32 - (submat - 1)).max(1);
                        let mut w2_ = vwin(d, (submat - 1), i32::min(w2_n, i32::max(1, (matsiz))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (submat - 1)).max(1);
                        let mut w4_ = vwin(e, (submat - 1), i32::min(w4_n, i32::max(1, (matsiz))));
                        let w4_o = w4_.clone();
                        let w6_n = (work.len() as i32 - (((iblo + submat) - 1) - 1)).max(1);
                        let mut w6_ = vwin(
                            work,
                            (((iblo + submat) - 1) - 1),
                            i32::min(w6_n, i32::max(1, (matsiz))),
                        );
                        let w6_o = w6_.clone();
                        let w8_n = (work.len() as i32 - (((ibhi + submat) - 1) - 1)).max(1);
                        let mut w8_ = vwin(
                            work,
                            (((ibhi + submat) - 1) - 1),
                            i32::min(w8_n, i32::max(1, (matsiz))),
                        );
                        let w8_o = w8_.clone();
                        let w10_n = (work.len() as i32 - (qbase - 1)).max(1);
                        let mut w10_ = vwin(
                            work,
                            (qbase - 1),
                            i32::min(w10_n, i32::max(1, (smlsiz) * (matsiz))),
                        );
                        let w10_o = w10_.clone();
                        let w12_n = (work.len() as i32 - (wbase - 1)).max(1);
                        let mut w12_ = vwin(
                            work,
                            (wbase - 1),
                            i32::min(w12_n, i32::max(1, 2 * (matsiz))),
                        );
                        let w12_o = w12_.clone();
                        let t_ = dsteqr_boundary_br(
                            matsiz, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_, smlsiz,
                            &mut w12_,
                        )?;
                        info = t_;
                        vput_(
                            d,
                            (submat - 1),
                            i32::min(w2_n, i32::max(1, (matsiz))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (submat - 1),
                            i32::min(w4_n, i32::max(1, (matsiz))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            (((iblo + submat) - 1) - 1),
                            i32::min(w6_n, i32::max(1, (matsiz))),
                            &w6_,
                            &w6_o,
                        );
                        vput_(
                            work,
                            (((ibhi + submat) - 1) - 1),
                            i32::min(w8_n, i32::max(1, (matsiz))),
                            &w8_,
                            &w8_o,
                        );
                        vput_(
                            work,
                            (qbase - 1),
                            i32::min(w10_n, i32::max(1, (smlsiz) * (matsiz))),
                            &w10_,
                            &w10_o,
                        );
                        vput_(
                            work,
                            (wbase - 1),
                            i32::min(w12_n, i32::max(1, 2 * (matsiz))),
                            &w12_,
                            &w12_o,
                        );
                    }
                    if (info != 0) {
                        break 'l130;
                    }
                    k = 1;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (submat, iwork[i], 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            iwork[((indxq + j) - 1)] = k;
                            k = (k + 1);

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            'l80: loop {
                if (subpbs > 1) {
                    wantq = (subpbs > 2);
                    nmerge = (subpbs / 2);
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nmerge, 1);
                        merge = lo_;
                        while (st_ > 0 && merge <= hi_) || (st_ < 0 && merge >= hi_) {
                            {
                                let w2_n = (iwork.len() as i32 - 0).max(1);
                                let mut w2_ = vwin(
                                    iwork,
                                    0,
                                    i32::min(w2_n, i32::max(1, i32::max(1, 7 * (n)))),
                                );
                                let w2_o = w2_.clone();
                                let w4_n = (work.len() as i32 - 0).max(1);
                                let mut w4_ = vwin(
                                    work,
                                    0,
                                    i32::min(
                                        w4_n,
                                        i32::max(
                                            1,
                                            i32::max(
                                                16 * (n),
                                                2 * (n) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                            ),
                                        ),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                let t_ = dlaed0_merge_pair(
                                    merge, nmerge, &mut w2_, wantq, d, e, &mut w4_, iblo, ibhi,
                                    iscr, iiwrk, indxq, 14,
                                )?;
                                submat = t_.0;
                                matsiz = t_.1;
                                msd2 = t_.2;
                                wrkbase = t_.3;
                                iwbase = t_.4;
                                kdefl = t_.5;
                                infom = t_.6;
                                vput_(
                                    iwork,
                                    0,
                                    i32::min(w2_n, i32::max(1, i32::max(1, 7 * (n)))),
                                    &w2_,
                                    &w2_o,
                                );
                                vput_(
                                    work,
                                    0,
                                    i32::min(
                                        w4_n,
                                        i32::max(
                                            1,
                                            i32::max(
                                                16 * (n),
                                                2 * (n) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                            ),
                                        ),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            if (infom != 0) {
                                info = infom;
                                break 'l130;
                            }

                            merge += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nmerge, 1);
                        merge = lo_;
                        while (st_ > 0 && merge <= hi_) || (st_ < 0 && merge >= hi_) {
                            iwork[merge] = iwork[(2 * merge)];

                            merge += st_;
                        }
                    }
                    subpbs = (subpbs / 2);
                    continue 'l80;
                }
                break 'l80;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    j = iwork[((indxq + i) - 1)];
                    work[((iscr + i) - 1)] = d[j];

                    i += st_;
                }
            }
            {
                let ow2_ = (iscr - 1);

                dcopy(n, &rview(work.get_data(), ow2_), 1, d, 1);
            }
            break 'l140;
        }

        info = ((((submat * (n + 1)) + submat) + matsiz) - 1);
    }

    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Single Precision implementation of `sstebr`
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
pub fn sstebr_work_size(n: i32) -> Result<(f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut d_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let d = &mut d_s;
    let mut e_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let e = &mut e_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut finish: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut m: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut start: i32 = 0;
    let mut eps: f32 = zero;
    let mut orgnrm: f32 = zero;
    let mut tiny: f32 = zero;
    lwork = -1;
    liwork = -1;
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if (n < 0) {
        info = -(1);
    }
    if (info == 0) {
        smlsiz = ilaenv(9, "SSTEBR", " ", 0, 0, 0, 0);
        if (n <= smlsiz) {
            lwmin = 1;
            liwmin = 1;
        } else {
            lwmin = imax(
                (16 * n),
                ((((2 * n) + (smlsiz * smlsiz)) + (2 * smlsiz)) - 2),
            );
            liwmin = imax(1, (7 * n));
        }
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
        if ((lwork < lwmin) && !(lquery)) {
            info = -(5);
        } else if ((liwork < liwmin) && !(lquery)) {
            info = -(7);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    } else if lquery {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if (n == 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if (n == 1) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    'l50: {
        if (n <= smlsiz) {
            {
                let r_ = ssterf(n, d, e)?;
                info = r_;
            }
            break 'l50;
        }
        orgnrm = {
            let r_ = slanst(Norm::Max, n, d, e);
            r_
        };
        if (orgnrm <= zero) {
            break 'l50;
        }
        eps = slamch(MachineParam::Eps);
        start = 1;
        'l10: loop {
            if (start <= n) {
                finish = start;
                'l20: loop {
                    if (finish < n) {
                        tiny =
                            ((eps * ((d[finish]).abs()).sqrt()) * ((d[(finish + 1)]).abs()).sqrt());
                        if ((e[finish]).abs() > tiny) {
                            finish = (finish + 1);
                            continue 'l20;
                        }
                    }
                    break 'l20;
                }
                m = ((finish - start) + 1);
                if (m == 1) {
                    start = (finish + 1);
                    continue 'l10;
                }
                if (m > smlsiz) {
                    orgnrm = {
                        let w2_ = vwin(
                            d,
                            (start - 1),
                            i32::min(d.len() as i32 - (start - 1), i32::max(1, (m))),
                        );
                        let w4_ = vwin(
                            e,
                            (start - 1),
                            i32::min(e.len() as i32 - (start - 1), i32::max(1, (m) - 1)),
                        );
                        let r_ = slanst(Norm::Max, m, &w2_, &w4_);
                        r_
                    };
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m - 1).max(1),
                            (((e.len() as i32 - (start - 1)).max(1) + (m - 1).max(1) - 1)
                                / (m - 1).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(e.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                (m - 1),
                                1,
                                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                                (m - 1),
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let w2_n = (d.len() as i32 - (start - 1)).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (start - 1)).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m))));
                        let w4_o = w4_.clone();
                        let w6_n = (work.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                        );
                        let w6_o = w6_.clone();
                        let w8_n = (iwork.len() as i32 - 0).max(1);
                        let mut w8_ =
                            vwin(iwork, 0, i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))));
                        let w8_o = w8_.clone();
                        let t_ = slaed0_br(m, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                        info = t_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                            &w6_,
                            &w6_o,
                        );
                        vput_(
                            iwork,
                            0,
                            i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))),
                            &w8_,
                            &w8_o,
                        );
                    }
                    if (info != 0) {
                        info = (((((((info / (m + 1)) + start) - 1) * (n + 1))
                            + (info % (m + 1)))
                            + start)
                            - 1);
                        break 'l50;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                one,
                                orgnrm,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                } else {
                    {
                        let w2_n = (m).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = ((m) - 1).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m) - 1)));
                        let w4_o = w4_.clone();
                        let r_ = ssterf(m, &mut w2_, &mut w4_)?;
                        info = r_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m) - 1)),
                            &w4_,
                            &w4_o,
                        );
                    }
                    if (info != 0) {
                        info = ((start * (n + 1)) + finish);
                        break 'l50;
                    }
                }
                start = (finish + 1);
                continue 'l10;
            }
            break 'l10;
        }
        {
            slasrt(SortOrder::Increasing, n, d)?;
            info = 0;
        }
    }

    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };
    iwork[1_i32] = liwmin;
    {
        return Ok((work[1_i32], iwork[1_i32]));
    }

    Ok((work[1_i32], iwork[1_i32]))
}

/// Real Single Precision implementation of `sstebr`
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
pub fn sstebr(
    n: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut finish: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut m: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut start: i32 = 0;
    let mut eps: f32 = zero;
    let mut orgnrm: f32 = zero;
    let mut tiny: f32 = zero;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if (n < 0) {
        info = -(1);
    }
    if (info == 0) {
        smlsiz = ilaenv(9, "SSTEBR", " ", 0, 0, 0, 0);
        if (n <= smlsiz) {
            lwmin = 1;
            liwmin = 1;
        } else {
            lwmin = imax(
                (16 * n),
                ((((2 * n) + (smlsiz * smlsiz)) + (2 * smlsiz)) - 2),
            );
            liwmin = imax(1, (7 * n));
        }
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
        if ((lwork < lwmin) && !(lquery)) {
            info = -(5);
        } else if ((liwork < liwmin) && !(lquery)) {
            info = -(7);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    if (n == 1) {
        {
            return Ok(info);
        }
    }
    'l50: {
        if (n <= smlsiz) {
            {
                let r_ = ssterf(n, d, e)?;
                info = r_;
            }
            break 'l50;
        }
        orgnrm = {
            let r_ = slanst(Norm::Max, n, d, e);
            r_
        };
        if (orgnrm <= zero) {
            break 'l50;
        }
        eps = slamch(MachineParam::Eps);
        start = 1;
        'l10: loop {
            if (start <= n) {
                finish = start;
                'l20: loop {
                    if (finish < n) {
                        tiny =
                            ((eps * ((d[finish]).abs()).sqrt()) * ((d[(finish + 1)]).abs()).sqrt());
                        if ((e[finish]).abs() > tiny) {
                            finish = (finish + 1);
                            continue 'l20;
                        }
                    }
                    break 'l20;
                }
                m = ((finish - start) + 1);
                if (m == 1) {
                    start = (finish + 1);
                    continue 'l10;
                }
                if (m > smlsiz) {
                    orgnrm = {
                        let w2_ = vwin(
                            d,
                            (start - 1),
                            i32::min(d.len() as i32 - (start - 1), i32::max(1, (m))),
                        );
                        let w4_ = vwin(
                            e,
                            (start - 1),
                            i32::min(e.len() as i32 - (start - 1), i32::max(1, (m) - 1)),
                        );
                        let r_ = slanst(Norm::Max, m, &w2_, &w4_);
                        r_
                    };
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m - 1).max(1),
                            (((e.len() as i32 - (start - 1)).max(1) + (m - 1).max(1) - 1)
                                / (m - 1).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(e.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                (m - 1),
                                1,
                                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                                (m - 1),
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let w2_n = (d.len() as i32 - (start - 1)).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (start - 1)).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m))));
                        let w4_o = w4_.clone();
                        let w6_n = (work.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                        );
                        let w6_o = w6_.clone();
                        let w8_n = (iwork.len() as i32 - 0).max(1);
                        let mut w8_ =
                            vwin(iwork, 0, i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))));
                        let w8_o = w8_.clone();
                        let t_ = slaed0_br(m, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                        info = t_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                            &w6_,
                            &w6_o,
                        );
                        vput_(
                            iwork,
                            0,
                            i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))),
                            &w8_,
                            &w8_o,
                        );
                    }
                    if (info != 0) {
                        info = (((((((info / (m + 1)) + start) - 1) * (n + 1))
                            + (info % (m + 1)))
                            + start)
                            - 1);
                        break 'l50;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            slascl(
                                MatrixType::General,
                                0,
                                0,
                                one,
                                orgnrm,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                } else {
                    {
                        let w2_n = (m).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = ((m) - 1).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m) - 1)));
                        let w4_o = w4_.clone();
                        let r_ = ssterf(m, &mut w2_, &mut w4_)?;
                        info = r_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m) - 1)),
                            &w4_,
                            &w4_o,
                        );
                    }
                    if (info != 0) {
                        info = ((start * (n + 1)) + finish);
                        break 'l50;
                    }
                }
                start = (finish + 1);
                continue 'l10;
            }
            break 'l10;
        }
        {
            slasrt(SortOrder::Increasing, n, d)?;
            info = 0;
        }
    }

    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };
    iwork[1_i32] = liwmin;
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dstebr`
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
pub fn dstebr_work_size(n: i32) -> Result<(f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut d_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let d = &mut d_s;
    let mut e_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let e = &mut e_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut finish: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut m: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut start: i32 = 0;
    let mut eps: f64 = zero;
    let mut orgnrm: f64 = zero;
    let mut tiny: f64 = zero;
    lwork = -1;
    liwork = -1;
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if (n < 0) {
        info = -(1);
    }
    if (info == 0) {
        smlsiz = ilaenv(9, "DSTEBR", " ", 0, 0, 0, 0);
        if (n <= smlsiz) {
            lwmin = 1;
            liwmin = 1;
        } else {
            lwmin = imax(
                (16 * n),
                ((((2 * n) + (smlsiz * smlsiz)) + (2 * smlsiz)) - 2),
            );
            liwmin = imax(1, (7 * n));
        }
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
        if ((lwork < lwmin) && !(lquery)) {
            info = -(5);
        } else if ((liwork < liwmin) && !(lquery)) {
            info = -(7);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    } else if lquery {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if (n == 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if (n == 1) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    'l50: {
        if (n <= smlsiz) {
            {
                let r_ = dsterf(n, d, e)?;
                info = r_;
            }
            break 'l50;
        }
        orgnrm = {
            let r_ = dlanst(Norm::Max, n, d, e);
            r_
        };
        if (orgnrm <= zero) {
            break 'l50;
        }
        eps = dlamch(MachineParam::Eps);
        start = 1;
        'l10: loop {
            if (start <= n) {
                finish = start;
                'l20: loop {
                    if (finish < n) {
                        tiny =
                            ((eps * ((d[finish]).abs()).sqrt()) * ((d[(finish + 1)]).abs()).sqrt());
                        if ((e[finish]).abs() > tiny) {
                            finish = (finish + 1);
                            continue 'l20;
                        }
                    }
                    break 'l20;
                }
                m = ((finish - start) + 1);
                if (m == 1) {
                    start = (finish + 1);
                    continue 'l10;
                }
                if (m > smlsiz) {
                    orgnrm = {
                        let w2_ = vwin(
                            d,
                            (start - 1),
                            i32::min(d.len() as i32 - (start - 1), i32::max(1, (m))),
                        );
                        let w4_ = vwin(
                            e,
                            (start - 1),
                            i32::min(e.len() as i32 - (start - 1), i32::max(1, (m) - 1)),
                        );
                        let r_ = dlanst(Norm::Max, m, &w2_, &w4_);
                        r_
                    };
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m - 1).max(1),
                            (((e.len() as i32 - (start - 1)).max(1) + (m - 1).max(1) - 1)
                                / (m - 1).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(e.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                (m - 1),
                                1,
                                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                                (m - 1),
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let w2_n = (d.len() as i32 - (start - 1)).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (start - 1)).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m))));
                        let w4_o = w4_.clone();
                        let w6_n = (work.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                        );
                        let w6_o = w6_.clone();
                        let w8_n = (iwork.len() as i32 - 0).max(1);
                        let mut w8_ =
                            vwin(iwork, 0, i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))));
                        let w8_o = w8_.clone();
                        let t_ = dlaed0_br(m, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                        info = t_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                            &w6_,
                            &w6_o,
                        );
                        vput_(
                            iwork,
                            0,
                            i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))),
                            &w8_,
                            &w8_o,
                        );
                    }
                    if (info != 0) {
                        info = (((((((info / (m + 1)) + start) - 1) * (n + 1))
                            + (info % (m + 1)))
                            + start)
                            - 1);
                        break 'l50;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                one,
                                orgnrm,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                } else {
                    {
                        let w2_n = (m).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = ((m) - 1).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m) - 1)));
                        let w4_o = w4_.clone();
                        let r_ = dsterf(m, &mut w2_, &mut w4_)?;
                        info = r_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m) - 1)),
                            &w4_,
                            &w4_o,
                        );
                    }
                    if (info != 0) {
                        info = ((start * (n + 1)) + finish);
                        break 'l50;
                    }
                }
                start = (finish + 1);
                continue 'l10;
            }
            break 'l10;
        }
        {
            dlasrt(SortOrder::Increasing, n, d)?;
            info = 0;
        }
    }

    work[1_i32] = fr(lwmin);
    iwork[1_i32] = liwmin;
    {
        return Ok((work[1_i32], iwork[1_i32]));
    }

    Ok((work[1_i32], iwork[1_i32]))
}

/// Real Double Precision implementation of `dstebr`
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
pub fn dstebr(
    n: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut finish: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut m: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut start: i32 = 0;
    let mut eps: f64 = zero;
    let mut orgnrm: f64 = zero;
    let mut tiny: f64 = zero;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if (n < 0) {
        info = -(1);
    }
    if (info == 0) {
        smlsiz = ilaenv(9, "DSTEBR", " ", 0, 0, 0, 0);
        if (n <= smlsiz) {
            lwmin = 1;
            liwmin = 1;
        } else {
            lwmin = imax(
                (16 * n),
                ((((2 * n) + (smlsiz * smlsiz)) + (2 * smlsiz)) - 2),
            );
            liwmin = imax(1, (7 * n));
        }
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
        if ((lwork < lwmin) && !(lquery)) {
            info = -(5);
        } else if ((liwork < liwmin) && !(lquery)) {
            info = -(7);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    if (n == 0) {
        {
            return Ok(info);
        }
    }
    if (n == 1) {
        {
            return Ok(info);
        }
    }
    'l50: {
        if (n <= smlsiz) {
            {
                let r_ = dsterf(n, d, e)?;
                info = r_;
            }
            break 'l50;
        }
        orgnrm = {
            let r_ = dlanst(Norm::Max, n, d, e);
            r_
        };
        if (orgnrm <= zero) {
            break 'l50;
        }
        eps = dlamch(MachineParam::Eps);
        start = 1;
        'l10: loop {
            if (start <= n) {
                finish = start;
                'l20: loop {
                    if (finish < n) {
                        tiny =
                            ((eps * ((d[finish]).abs()).sqrt()) * ((d[(finish + 1)]).abs()).sqrt());
                        if ((e[finish]).abs() > tiny) {
                            finish = (finish + 1);
                            continue 'l20;
                        }
                    }
                    break 'l20;
                }
                m = ((finish - start) + 1);
                if (m == 1) {
                    start = (finish + 1);
                    continue 'l10;
                }
                if (m > smlsiz) {
                    orgnrm = {
                        let w2_ = vwin(
                            d,
                            (start - 1),
                            i32::min(d.len() as i32 - (start - 1), i32::max(1, (m))),
                        );
                        let w4_ = vwin(
                            e,
                            (start - 1),
                            i32::min(e.len() as i32 - (start - 1), i32::max(1, (m) - 1)),
                        );
                        let r_ = dlanst(Norm::Max, m, &w2_, &w4_);
                        r_
                    };
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m - 1).max(1),
                            (((e.len() as i32 - (start - 1)).max(1) + (m - 1).max(1) - 1)
                                / (m - 1).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(e.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                orgnrm,
                                one,
                                (m - 1),
                                1,
                                &mut MatMut::new(&mut e.get_data_mut()[o0_..], l0_, l0_, c0_),
                                (m - 1),
                            )?;
                        }
                        info = 0;
                    }
                    {
                        let w2_n = (d.len() as i32 - (start - 1)).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = (e.len() as i32 - (start - 1)).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m))));
                        let w4_o = w4_.clone();
                        let w6_n = (work.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                        );
                        let w6_o = w6_.clone();
                        let w8_n = (iwork.len() as i32 - 0).max(1);
                        let mut w8_ =
                            vwin(iwork, 0, i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))));
                        let w8_o = w8_.clone();
                        let t_ = dlaed0_br(m, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                        info = t_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(
                            work,
                            0,
                            i32::min(
                                w6_n,
                                i32::max(
                                    1,
                                    i32::max(
                                        16 * (m),
                                        2 * (m) + (smlsiz) * (smlsiz) + 2 * (smlsiz) - 2,
                                    ),
                                ),
                            ),
                            &w6_,
                            &w6_o,
                        );
                        vput_(
                            iwork,
                            0,
                            i32::min(w8_n, i32::max(1, i32::max(1, 7 * (m)))),
                            &w8_,
                            &w8_o,
                        );
                    }
                    if (info != 0) {
                        info = (((((((info / (m + 1)) + start) - 1) * (n + 1))
                            + (info % (m + 1)))
                            + start)
                            - 1);
                        break 'l50;
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (m).max(1),
                            (((d.len() as i32 - (start - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                                .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((start - 1).max(0) as usize).min(d.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (1)))) as usize,
                            );
                            dlascl(
                                MatrixType::General,
                                0,
                                0,
                                one,
                                orgnrm,
                                m,
                                1,
                                &mut MatMut::new(&mut d.get_data_mut()[o0_..], l0_, l0_, c0_),
                                m,
                            )?;
                        }
                        info = 0;
                    }
                } else {
                    {
                        let w2_n = (m).max(1);
                        let mut w2_ = vwin(d, (start - 1), i32::min(w2_n, i32::max(1, (m))));
                        let w2_o = w2_.clone();
                        let w4_n = ((m) - 1).max(1);
                        let mut w4_ = vwin(e, (start - 1), i32::min(w4_n, i32::max(1, (m) - 1)));
                        let w4_o = w4_.clone();
                        let r_ = dsterf(m, &mut w2_, &mut w4_)?;
                        info = r_;
                        vput_(
                            d,
                            (start - 1),
                            i32::min(w2_n, i32::max(1, (m))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            e,
                            (start - 1),
                            i32::min(w4_n, i32::max(1, (m) - 1)),
                            &w4_,
                            &w4_o,
                        );
                    }
                    if (info != 0) {
                        info = ((start * (n + 1)) + finish);
                        break 'l50;
                    }
                }
                start = (finish + 1);
                continue 'l10;
            }
            break 'l10;
        }
        {
            dlasrt(SortOrder::Increasing, n, d)?;
            info = 0;
        }
    }

    work[1_i32] = fr(lwmin);
    iwork[1_i32] = liwmin;
    {
        return Ok(info);
    }

    Ok(info)
}
