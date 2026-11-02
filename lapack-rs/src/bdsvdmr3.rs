//! Bidiagonal SVD by MRRR on the Golub-Kahan matrix: `bdsvdmr3` and its building blocks.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `bdsvdmr3` computes the singular values and, optionally, the singular vectors of a real upper or lower bidiagonal matrix `B` by the MRRR algorithm (multiple relatively robust representations) applied to its Golub-Kahan tridiagonal matrix `T_GK` of order `2n`, whose eigenvalues are plus and minus the singular values of `B` and whose eigenvectors interleave the left and right singular vectors. It can return all singular values, those in an interval (`range = Value`), or by index (`range = Index`). If the MRRR path reports a failure or its output fails a finiteness audit, it falls back to `bdsdc`; `iwork[1]` records which path ran (`1` MRRR, `2` fallback after a failure, `3` fallback after the audit).
//!
//! The module also holds the pieces: `bdtgk` (forms `T_GK` and its Gerschgorin intervals), `lar1v_tgk` / `lar1v2_tgk` (twisted-factorization eigenvector computation, one or two shifts at once), `larrb_tgk` with its Sturm-count helpers `larrbtgk_sturm_slow` and `larrbtgk_sturm4` (bisection refinement), `larrf_tgk` (a new shifted representation), `larrv_tgk` (the MRRR eigenvector tree), `bsort` (sort singular values and vectors into decreasing order) and `bdsvdmr3_work`, the all-singular-values workhorse.
//!
//! # Arguments
//! - `uplo`, `jobz`, `range`, `n`, `d`, `e`, `vl`, `vu`, `il`, `iu`: the bidiagonal `B` (diagonal `d`, off-diagonal `e`), whether vectors are wanted and which singular values.
//! - `s`: `[out]` the selected singular values in decreasing order. `z`: `[out]` with `jobz = Vectors`, `U` in rows `1..=n` and `V` in rows `n+1..=2n`.
//! - `work`, `iwork`: workspaces; use `bdsvdmr3_work_size` (driver) or `bdsvdmr3_work_work_size` for the lengths.
//!
//! # Errors
//! Validates the options and dimensions as the reference does.
//!
//! # Returns
//! `Ok((ns, info))`: the number of singular values found and the status.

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

use crate::bdsdc::{dbdsdc, sbdsdc};
use crate::blas::axpy::{daxpy, saxpy};
use crate::blas::copy::{dcopy, scopy};
use crate::blas::dot::{ddot, sdot};
use crate::blas::lsame::lsame;
use crate::blas::nrm2::{dnrm2, snrm2};
use crate::blas::scal::{dscal, sscal};
use crate::blas::swap::{dswap, sswap};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::larnv::{dlarnv, slarnv};
use crate::laset::{dlaset, slaset};
use crate::lasq1::{dlasq1, slasq1};
use crate::options::*;
use crate::roundup_lwork::sroundup_lwork;
use crate::stein::{dstein, sstein};

type Fa<T> = FortranArray<T>;

/// `*LARNV` with the 4-element seed held in a `FortranArray`, as the reference
/// threads it between routines.
fn larnv_seed<T: Number>(
    f: impl Fn(i32, &mut [i32; 4], i32, &mut Fa<T>) -> (),
    idist: i32,
    iseed: &mut Fa<i32>,
    n: i32,
    x: &mut Fa<T>,
) {
    let mut s = [iseed[1_i32], iseed[2_i32], iseed[3_i32], iseed[4_i32]];
    f(idist, &mut s, n, x);
    for (k, v) in s.iter().enumerate() {
        iseed[k as i32 + 1] = *v;
    }
}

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

/// Real Single Precision implementation of `sbdtgk`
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
pub fn sbdtgk(
    uplo: Uplo,
    n: i32,
    d: &Fa<f32>,
    e: &Fa<f32>,
    mut dtgk: &mut Fa<f32>,
    mut etgk: &mut Fa<f32>,
    mut gersch: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut m: i32 = 0;
    let mut rad: f32 = zero;
    m = (2 * n);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            dtgk[i] = zero;

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            etgk[((2 * i) - 1)] = d[i];

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            etgk[(2 * i)] = e[i];

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            rad = zero;
            if (i > 1) {
                rad = (rad + (etgk[(i - 1)]).abs());
            }
            if (i < m) {
                rad = (rad + (etgk[i]).abs());
            }
            gersch[((2 * i) - 1)] = -(rad);
            gersch[(2 * i)] = rad;

            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dbdtgk`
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
pub fn dbdtgk(
    uplo: Uplo,
    n: i32,
    d: &Fa<f64>,
    e: &Fa<f64>,
    mut dtgk: &mut Fa<f64>,
    mut etgk: &mut Fa<f64>,
    mut gersch: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut m: i32 = 0;
    let mut rad: f64 = zero;
    m = (2 * n);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            dtgk[i] = zero;

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            etgk[((2 * i) - 1)] = d[i];

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            etgk[(2 * i)] = e[i];

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            rad = zero;
            if (i > 1) {
                rad = (rad + (etgk[(i - 1)]).abs());
            }
            if (i < m) {
                rad = (rad + (etgk[i]).abs());
            }
            gersch[((2 * i) - 1)] = -(rad);
            gersch[(2 * i)] = rad;

            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Single Precision implementation of `slar1v_tgk`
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
pub fn slar1v_tgk(
    rep: char,
    n: i32,
    b1: i32,
    bn: i32,
    sigma: f32,
    d: &Fa<f32>,
    l: &Fa<f32>,
    ld: &Fa<f32>,
    lld: &Fa<f32>,
    eval: f32,
    gersch: &Fa<f32>,
    mut z: &mut Fa<f32>,
    ztz_out: &mut f32,
    mingma_out: &mut f32,
    r_out: &mut i32,
    mut isuppz: &mut Fa<i32>,
    mut work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut ztz = *ztz_out;
    let mut mingma = *mingma_out;
    let mut r_ = *r_out;
    let mut sawnan: bool = false;
    let mut tgk: bool = false;
    let mut from: i32 = 0;
    let mut i: i32 = 0;
    let mut indp: i32 = 0;
    let mut inds: i32 = 0;
    let mut indumn: i32 = 0;
    let mut j: i32 = 0;
    let mut r1: i32 = 0;
    let mut r2: i32 = 0;
    let mut to: i32 = 0;
    let mut dminus: f32 = zero;
    let mut dplus: f32 = zero;
    let mut eps: f32 = zero;
    let mut s: f32 = zero;
    let mut tmp: f32 = zero;
    tgk = lsame(rep, 'T');
    eps = slamch(MachineParam::Precision);
    'l40: {
        if (r_ == 0) {
            r1 = b1;
            r2 = bn;
            'l20: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (b1, bn, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if ((eval >= gersch[((2 * i) - 1)]) && (eval <= gersch[(2 * i)])) {
                            r1 = i;
                            break 'l20;
                        }

                        i += st_;
                    }
                }
                break 'l40;
            }

            {
                let (lo_, hi_, st_): (i32, i32, i32) = (bn, b1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if ((eval >= gersch[((2 * i) - 1)]) && (eval <= gersch[(2 * i)])) {
                        r2 = i;
                        break 'l40;
                    }

                    i += st_;
                }
            }
        } else {
            r1 = r_;
            r2 = r_;
        }
    }

    indumn = n;
    inds = ((2 * n) + 1);
    indp = ((3 * n) + 1);
    sawnan = false;
    if tgk {
        dplus = (d[b1] - sigma);
        work[((inds + b1) - 1)] = dplus;
        if (dplus == zero) {
            sawnan = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (r2 - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = (l[i] / dplus);
                dplus = ((d[(i + 1)] - sigma) - (work[i] * l[i]));
                work[(inds + i)] = dplus;
                if (dplus == zero) {
                    sawnan = true;
                }

                i += st_;
            }
        }
    } else {
        if (b1 == 1) {
            work[inds] = zero;
        } else {
            work[inds] = lld[(b1 - 1)];
        }
        s = (work[inds] - sigma);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (r2 - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                dplus = (d[i] + s);
                work[i] = (ld[i] / dplus);
                work[(inds + i)] = ((s * work[i]) * l[i]);
                s = (work[(inds + i)] - sigma);

                i += st_;
            }
        }
        if !((s > zero) || (s < one)) {
            sawnan = true;
            j = (b1 + 1);
            'l60: loop {
                if ((work[(inds + j)] > zero) || (work[(inds + j)] < one)) {
                    j = (j + 1);
                    continue 'l60;
                }
                break 'l60;
            }
            work[(inds + j)] = lld[j];
            s = (work[(inds + j)] - sigma);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), (r2 - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    dplus = (d[i] + s);
                    work[i] = (ld[i] / dplus);
                    if (work[i] == zero) {
                        work[(inds + i)] = lld[i];
                    } else {
                        work[(inds + i)] = ((s * work[i]) * l[i]);
                    }
                    s = (work[(inds + i)] - sigma);

                    i += st_;
                }
            }
        }
    }
    if tgk {
        dminus = (d[bn] - sigma);
        work[((indp + bn) - 1)] = zero;
        if (dminus == zero) {
            sawnan = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), r1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[(indumn + i)] = (l[i] / dminus);
                dminus = ((d[i] - sigma) - (work[(indumn + i)] * l[i]));
                work[((indp + i) - 1)] = (dminus - (d[i] - sigma));
                if (dminus == zero) {
                    sawnan = true;
                }

                i += st_;
            }
        }
    } else {
        work[((indp + bn) - 1)] = (d[bn] - sigma);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), r1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                dminus = (lld[i] + work[(indp + i)]);
                tmp = (d[i] / dminus);
                work[(indumn + i)] = (l[i] * tmp);
                work[((indp + i) - 1)] = ((work[(indp + i)] * tmp) - sigma);

                i += st_;
            }
        }
        tmp = work[((indp + r1) - 1)];
        if !((tmp > zero) || (tmp < one)) {
            sawnan = true;
            j = (bn - 3);
            'l90: loop {
                if ((work[(indp + j)] > zero) || (work[(indp + j)] < one)) {
                    j = (j - 1);
                    continue 'l90;
                }
                break 'l90;
            }
            work[(indp + j)] = (d[(j + 1)] - sigma);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (j, r1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    dminus = (lld[i] + work[(indp + i)]);
                    tmp = (d[i] / dminus);
                    work[(indumn + i)] = (l[i] * tmp);
                    if (tmp == zero) {
                        work[((indp + i) - 1)] = (d[i] - sigma);
                    } else {
                        work[((indp + i) - 1)] = ((work[(indp + i)] * tmp) - sigma);
                    }

                    i += st_;
                }
            }
        }
    }
    mingma = (work[((inds + r1) - 1)] + work[((indp + r1) - 1)]);
    if (mingma == zero) {
        mingma = (eps * work[((inds + r1) - 1)]);
    }
    r_ = r1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (r1, (r2 - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            tmp = (work[(inds + i)] + work[(indp + i)]);
            if (tmp == zero) {
                tmp = (eps * work[(inds + i)]);
            }
            if ((tmp).abs() < (mingma).abs()) {
                mingma = tmp;
                r_ = (i + 1);
            }

            i += st_;
        }
    }
    isuppz[1_i32] = b1;
    isuppz[2_i32] = bn;
    z[r_] = one;
    ztz = one;
    if !(sawnan) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((r_ - 1), b1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                z[i] = -(work[i] * z[(i + 1)]);
                ztz = (ztz + (z[i] * z[i]));

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), bn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                z[i] = -(work[((indumn + i) - 1)] * z[(i - 1)]);
                ztz = (ztz + (z[i] * z[i]));

                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((r_ - 1), b1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (z[(i + 1)] == zero) {
                    if tgk {
                        z[i] = -((l[(i + 1)] / l[i]) * z[(i + 2)]);
                    } else {
                        z[i] = -((ld[(i + 1)] / ld[i]) * z[(i + 2)]);
                    }
                } else {
                    z[i] = -(work[i] * z[(i + 1)]);
                }
                ztz = (ztz + (z[i] * z[i]));

                i += st_;
            }
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (r_, (bn - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (z[i] == zero) {
                    if tgk {
                        z[(i + 1)] = -((l[(i - 1)] / l[i]) * z[(i - 1)]);
                    } else {
                        z[(i + 1)] = -((ld[(i - 1)] / ld[i]) * z[(i - 1)]);
                    }
                } else {
                    z[(i + 1)] = -(work[(indumn + i)] * z[i]);
                }
                ztz = (ztz + (z[(i + 1)] * z[(i + 1)]));

                i += st_;
            }
        }
    }
    {
        *ztz_out = ztz;
        *mingma_out = mingma;
        *r_out = r_;
        return Ok(());
    }

    *ztz_out = ztz;
    *mingma_out = mingma;
    *r_out = r_;
    Ok(())
}

/// Real Double Precision implementation of `dlar1v_tgk`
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
pub fn dlar1v_tgk(
    rep: char,
    n: i32,
    b1: i32,
    bn: i32,
    sigma: f64,
    d: &Fa<f64>,
    l: &Fa<f64>,
    ld: &Fa<f64>,
    lld: &Fa<f64>,
    eval: f64,
    gersch: &Fa<f64>,
    mut z: &mut Fa<f64>,
    ztz_out: &mut f64,
    mingma_out: &mut f64,
    r_out: &mut i32,
    mut isuppz: &mut Fa<i32>,
    mut work: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut ztz = *ztz_out;
    let mut mingma = *mingma_out;
    let mut r_ = *r_out;
    let mut sawnan: bool = false;
    let mut tgk: bool = false;
    let mut from: i32 = 0;
    let mut i: i32 = 0;
    let mut indp: i32 = 0;
    let mut inds: i32 = 0;
    let mut indumn: i32 = 0;
    let mut j: i32 = 0;
    let mut r1: i32 = 0;
    let mut r2: i32 = 0;
    let mut to: i32 = 0;
    let mut dminus: f64 = zero;
    let mut dplus: f64 = zero;
    let mut eps: f64 = zero;
    let mut s: f64 = zero;
    let mut tmp: f64 = zero;
    tgk = lsame(rep, 'T');
    eps = dlamch(MachineParam::Precision);
    'l40: {
        if (r_ == 0) {
            r1 = b1;
            r2 = bn;
            'l20: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (b1, bn, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if ((eval >= gersch[((2 * i) - 1)]) && (eval <= gersch[(2 * i)])) {
                            r1 = i;
                            break 'l20;
                        }

                        i += st_;
                    }
                }
                break 'l40;
            }

            {
                let (lo_, hi_, st_): (i32, i32, i32) = (bn, b1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if ((eval >= gersch[((2 * i) - 1)]) && (eval <= gersch[(2 * i)])) {
                        r2 = i;
                        break 'l40;
                    }

                    i += st_;
                }
            }
        } else {
            r1 = r_;
            r2 = r_;
        }
    }

    indumn = n;
    inds = ((2 * n) + 1);
    indp = ((3 * n) + 1);
    sawnan = false;
    if tgk {
        dplus = (d[b1] - sigma);
        work[((inds + b1) - 1)] = dplus;
        if (dplus == zero) {
            sawnan = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (r2 - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[i] = (l[i] / dplus);
                dplus = ((d[(i + 1)] - sigma) - (work[i] * l[i]));
                work[(inds + i)] = dplus;
                if (dplus == zero) {
                    sawnan = true;
                }

                i += st_;
            }
        }
    } else {
        if (b1 == 1) {
            work[inds] = zero;
        } else {
            work[inds] = lld[(b1 - 1)];
        }
        s = (work[inds] - sigma);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (r2 - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                dplus = (d[i] + s);
                work[i] = (ld[i] / dplus);
                work[(inds + i)] = ((s * work[i]) * l[i]);
                s = (work[(inds + i)] - sigma);

                i += st_;
            }
        }
        if !((s > zero) || (s < one)) {
            sawnan = true;
            j = (b1 + 1);
            'l60: loop {
                if ((work[(inds + j)] > zero) || (work[(inds + j)] < one)) {
                    j = (j + 1);
                    continue 'l60;
                }
                break 'l60;
            }
            work[(inds + j)] = lld[j];
            s = (work[(inds + j)] - sigma);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), (r2 - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    dplus = (d[i] + s);
                    work[i] = (ld[i] / dplus);
                    if (work[i] == zero) {
                        work[(inds + i)] = lld[i];
                    } else {
                        work[(inds + i)] = ((s * work[i]) * l[i]);
                    }
                    s = (work[(inds + i)] - sigma);

                    i += st_;
                }
            }
        }
    }
    if tgk {
        dminus = (d[bn] - sigma);
        work[((indp + bn) - 1)] = zero;
        if (dminus == zero) {
            sawnan = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), r1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                work[(indumn + i)] = (l[i] / dminus);
                dminus = ((d[i] - sigma) - (work[(indumn + i)] * l[i]));
                work[((indp + i) - 1)] = (dminus - (d[i] - sigma));
                if (dminus == zero) {
                    sawnan = true;
                }

                i += st_;
            }
        }
    } else {
        work[((indp + bn) - 1)] = (d[bn] - sigma);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), r1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                dminus = (lld[i] + work[(indp + i)]);
                tmp = (d[i] / dminus);
                work[(indumn + i)] = (l[i] * tmp);
                work[((indp + i) - 1)] = ((work[(indp + i)] * tmp) - sigma);

                i += st_;
            }
        }
        tmp = work[((indp + r1) - 1)];
        if !((tmp > zero) || (tmp < one)) {
            sawnan = true;
            j = (bn - 3);
            'l90: loop {
                if ((work[(indp + j)] > zero) || (work[(indp + j)] < one)) {
                    j = (j - 1);
                    continue 'l90;
                }
                break 'l90;
            }
            work[(indp + j)] = (d[(j + 1)] - sigma);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (j, r1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    dminus = (lld[i] + work[(indp + i)]);
                    tmp = (d[i] / dminus);
                    work[(indumn + i)] = (l[i] * tmp);
                    if (tmp == zero) {
                        work[((indp + i) - 1)] = (d[i] - sigma);
                    } else {
                        work[((indp + i) - 1)] = ((work[(indp + i)] * tmp) - sigma);
                    }

                    i += st_;
                }
            }
        }
    }
    mingma = (work[((inds + r1) - 1)] + work[((indp + r1) - 1)]);
    if (mingma == zero) {
        mingma = (eps * work[((inds + r1) - 1)]);
    }
    r_ = r1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (r1, (r2 - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            tmp = (work[(inds + i)] + work[(indp + i)]);
            if (tmp == zero) {
                tmp = (eps * work[(inds + i)]);
            }
            if ((tmp).abs() < (mingma).abs()) {
                mingma = tmp;
                r_ = (i + 1);
            }

            i += st_;
        }
    }
    isuppz[1_i32] = b1;
    isuppz[2_i32] = bn;
    z[r_] = one;
    ztz = one;
    if !(sawnan) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((r_ - 1), b1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                z[i] = -(work[i] * z[(i + 1)]);
                ztz = (ztz + (z[i] * z[i]));

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), bn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                z[i] = -(work[((indumn + i) - 1)] * z[(i - 1)]);
                ztz = (ztz + (z[i] * z[i]));

                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((r_ - 1), b1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (z[(i + 1)] == zero) {
                    if tgk {
                        z[i] = -((l[(i + 1)] / l[i]) * z[(i + 2)]);
                    } else {
                        z[i] = -((ld[(i + 1)] / ld[i]) * z[(i + 2)]);
                    }
                } else {
                    z[i] = -(work[i] * z[(i + 1)]);
                }
                ztz = (ztz + (z[i] * z[i]));

                i += st_;
            }
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (r_, (bn - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (z[i] == zero) {
                    if tgk {
                        z[(i + 1)] = -((l[(i - 1)] / l[i]) * z[(i - 1)]);
                    } else {
                        z[(i + 1)] = -((ld[(i - 1)] / ld[i]) * z[(i - 1)]);
                    }
                } else {
                    z[(i + 1)] = -(work[(indumn + i)] * z[i]);
                }
                ztz = (ztz + (z[(i + 1)] * z[(i + 1)]));

                i += st_;
            }
        }
    }
    {
        *ztz_out = ztz;
        *mingma_out = mingma;
        *r_out = r_;
        return Ok(());
    }

    *ztz_out = ztz;
    *mingma_out = mingma;
    *r_out = r_;
    Ok(())
}

/// Real Single Precision implementation of `slar1v2_tgk`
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
pub fn slar1v2_tgk(
    rep: char,
    n: i32,
    b1: i32,
    bn: i32,
    sigma1: f32,
    sigma2: f32,
    d: &Fa<f32>,
    l: &Fa<f32>,
    ld: &Fa<f32>,
    lld: &Fa<f32>,
    eval1: f32,
    eval2: f32,
    gersch: &Fa<f32>,
    mut z1: &mut Fa<f32>,
    mut z2: &mut Fa<f32>,
    ztz1_out: &mut f32,
    ztz2_out: &mut f32,
    mingma1_out: &mut f32,
    mingma2_out: &mut f32,
    rone_out: &mut i32,
    rtwo_out: &mut i32,
    mut isup1: &mut Fa<i32>,
    mut isup2: &mut Fa<i32>,
    mut work1: &mut Fa<f32>,
    mut work2: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut ztz1 = *ztz1_out;
    let mut ztz2 = *ztz2_out;
    let mut mingma1 = *mingma1_out;
    let mut mingma2 = *mingma2_out;
    let mut rone = *rone_out;
    let mut rtwo = *rtwo_out;
    let mut bad1: bool = false;
    let mut bad2: bool = false;
    let mut tgk: bool = false;
    let mut i: i32 = 0;
    let mut indp: i32 = 0;
    let mut inds: i32 = 0;
    let mut indumn: i32 = 0;
    let mut r1a: i32 = 0;
    let mut r1b: i32 = 0;
    let mut r2a: i32 = 0;
    let mut r2b: i32 = 0;
    let mut dma: f32 = zero;
    let mut dmb: f32 = zero;
    let mut dpa: f32 = zero;
    let mut dpb: f32 = zero;
    let mut eps: f32 = zero;
    let mut sa: f32 = zero;
    let mut sb: f32 = zero;
    let mut tmpa: f32 = zero;
    let mut tmpb: f32 = zero;
    tgk = lsame(rep, 'T');
    eps = slamch(MachineParam::Precision);
    if (rone == 0) {
        r1a = b1;
        r2a = bn;
        'l40: {
            'l20: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (b1, bn, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if ((eval1 >= gersch[((2 * i) - 1)]) && (eval1 <= gersch[(2 * i)])) {
                            r1a = i;
                            break 'l20;
                        }

                        i += st_;
                    }
                }
                break 'l40;
            }

            {
                let (lo_, hi_, st_): (i32, i32, i32) = (bn, b1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if ((eval1 >= gersch[((2 * i) - 1)]) && (eval1 <= gersch[(2 * i)])) {
                        r2a = i;
                        break 'l40;
                    }

                    i += st_;
                }
            }
        }
    } else {
        r1a = rone;
        r2a = rone;
    }
    if (rtwo == 0) {
        r1b = b1;
        r2b = bn;
        'l80: {
            'l60: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (b1, bn, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if ((eval2 >= gersch[((2 * i) - 1)]) && (eval2 <= gersch[(2 * i)])) {
                            r1b = i;
                            break 'l60;
                        }

                        i += st_;
                    }
                }
                break 'l80;
            }

            {
                let (lo_, hi_, st_): (i32, i32, i32) = (bn, b1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if ((eval2 >= gersch[((2 * i) - 1)]) && (eval2 <= gersch[(2 * i)])) {
                        r2b = i;
                        break 'l80;
                    }

                    i += st_;
                }
            }
        }
    } else {
        r1b = rtwo;
        r2b = rtwo;
    }
    indumn = n;
    inds = ((2 * n) + 1);
    indp = ((3 * n) + 1);
    bad1 = false;
    bad2 = false;
    if tgk {
        dpa = (d[b1] - sigma1);
        work1[((inds + b1) - 1)] = dpa;
        if (dpa == zero) {
            bad1 = true;
        }
        dpb = (d[b1] - sigma2);
        work2[((inds + b1) - 1)] = dpb;
        if (dpb == zero) {
            bad2 = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (imax(r2a, r2b) - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i < r2a) {
                    work1[i] = (l[i] / dpa);
                    dpa = ((d[(i + 1)] - sigma1) - (work1[i] * l[i]));
                    work1[(inds + i)] = dpa;
                    if (dpa == zero) {
                        bad1 = true;
                    }
                }
                if (i < r2b) {
                    work2[i] = (l[i] / dpb);
                    dpb = ((d[(i + 1)] - sigma2) - (work2[i] * l[i]));
                    work2[(inds + i)] = dpb;
                    if (dpb == zero) {
                        bad2 = true;
                    }
                }

                i += st_;
            }
        }
    } else {
        if (b1 == 1) {
            work1[inds] = zero;
            work2[inds] = zero;
        } else {
            work1[inds] = lld[(b1 - 1)];
            work2[inds] = lld[(b1 - 1)];
        }
        sa = (work1[inds] - sigma1);
        sb = (work2[inds] - sigma2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (imax(r2a, r2b) - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i < r2a) {
                    dpa = (d[i] + sa);
                    work1[i] = (ld[i] / dpa);
                    work1[(inds + i)] = ((sa * work1[i]) * l[i]);
                    sa = (work1[(inds + i)] - sigma1);
                }
                if (i < r2b) {
                    dpb = (d[i] + sb);
                    work2[i] = (ld[i] / dpb);
                    work2[(inds + i)] = ((sb * work2[i]) * l[i]);
                    sb = (work2[(inds + i)] - sigma2);
                }

                i += st_;
            }
        }
        if !((sa > zero) || (sa < one)) {
            bad1 = true;
        }
        if !((sb > zero) || (sb < one)) {
            bad2 = true;
        }
    }
    if tgk {
        dma = (d[bn] - sigma1);
        work1[((indp + bn) - 1)] = zero;
        if (dma == zero) {
            bad1 = true;
        }
        dmb = (d[bn] - sigma2);
        work2[((indp + bn) - 1)] = zero;
        if (dmb == zero) {
            bad2 = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), imin(r1a, r1b), -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i >= r1a) {
                    work1[(indumn + i)] = (l[i] / dma);
                    dma = ((d[i] - sigma1) - (work1[(indumn + i)] * l[i]));
                    work1[((indp + i) - 1)] = (dma - (d[i] - sigma1));
                    if (dma == zero) {
                        bad1 = true;
                    }
                }
                if (i >= r1b) {
                    work2[(indumn + i)] = (l[i] / dmb);
                    dmb = ((d[i] - sigma2) - (work2[(indumn + i)] * l[i]));
                    work2[((indp + i) - 1)] = (dmb - (d[i] - sigma2));
                    if (dmb == zero) {
                        bad2 = true;
                    }
                }

                i += st_;
            }
        }
    } else {
        work1[((indp + bn) - 1)] = (d[bn] - sigma1);
        work2[((indp + bn) - 1)] = (d[bn] - sigma2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), imin(r1a, r1b), -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i >= r1a) {
                    dma = (lld[i] + work1[(indp + i)]);
                    tmpa = (d[i] / dma);
                    work1[(indumn + i)] = (l[i] * tmpa);
                    work1[((indp + i) - 1)] = ((work1[(indp + i)] * tmpa) - sigma1);
                }
                if (i >= r1b) {
                    dmb = (lld[i] + work2[(indp + i)]);
                    tmpb = (d[i] / dmb);
                    work2[(indumn + i)] = (l[i] * tmpb);
                    work2[((indp + i) - 1)] = ((work2[(indp + i)] * tmpb) - sigma2);
                }

                i += st_;
            }
        }
        tmpa = work1[((indp + r1a) - 1)];
        tmpb = work2[((indp + r1b) - 1)];
        if !((tmpa > zero) || (tmpa < one)) {
            bad1 = true;
        }
        if !((tmpb > zero) || (tmpb < one)) {
            bad2 = true;
        }
    }
    'l300: {
        if (bad1 || bad2) {
            break 'l300;
        }
        mingma1 = (work1[((inds + r1a) - 1)] + work1[((indp + r1a) - 1)]);
        if (mingma1 == zero) {
            mingma1 = (eps * work1[((inds + r1a) - 1)]);
        }
        rone = r1a;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (r1a, (r2a - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmpa = (work1[(inds + i)] + work1[(indp + i)]);
                if (tmpa == zero) {
                    tmpa = (eps * work1[(inds + i)]);
                }
                if ((tmpa).abs() < (mingma1).abs()) {
                    mingma1 = tmpa;
                    rone = (i + 1);
                }

                i += st_;
            }
        }
        mingma2 = (work2[((inds + r1b) - 1)] + work2[((indp + r1b) - 1)]);
        if (mingma2 == zero) {
            mingma2 = (eps * work2[((inds + r1b) - 1)]);
        }
        rtwo = r1b;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (r1b, (r2b - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmpb = (work2[(inds + i)] + work2[(indp + i)]);
                if (tmpb == zero) {
                    tmpb = (eps * work2[(inds + i)]);
                }
                if ((tmpb).abs() < (mingma2).abs()) {
                    mingma2 = tmpb;
                    rtwo = (i + 1);
                }

                i += st_;
            }
        }
        isup1[1_i32] = b1;
        isup1[2_i32] = bn;
        isup2[1_i32] = b1;
        isup2[2_i32] = bn;
        z1[rone] = one;
        z2[rtwo] = one;
        ztz1 = one;
        ztz2 = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imax(rone, rtwo) - 1), b1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i < rone) {
                    z1[i] = -(work1[i] * z1[(i + 1)]);
                    ztz1 = (ztz1 + (z1[i] * z1[i]));
                }
                if (i < rtwo) {
                    z2[i] = -(work2[i] * z2[(i + 1)]);
                    ztz2 = (ztz2 + (z2[i] * z2[i]));
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin(rone, rtwo) + 1), bn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i > rone) {
                    z1[i] = -(work1[((indumn + i) - 1)] * z1[(i - 1)]);
                    ztz1 = (ztz1 + (z1[i] * z1[i]));
                }
                if (i > rtwo) {
                    z2[i] = -(work2[((indumn + i) - 1)] * z2[(i - 1)]);
                    ztz2 = (ztz2 + (z2[i] * z2[i]));
                }

                i += st_;
            }
        }
        {
            *ztz1_out = ztz1;
            *ztz2_out = ztz2;
            *mingma1_out = mingma1;
            *mingma2_out = mingma2;
            *rone_out = rone;
            *rtwo_out = rtwo;
            return Ok(());
        }
    }

    {
        let w2_n = (work1.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work1, 0, w2_n);
        let w2_o = w2_.clone();
        slar1v_tgk(
            rep,
            n,
            b1,
            bn,
            sigma1,
            d,
            l,
            ld,
            lld,
            eval1,
            gersch,
            z1,
            &mut ztz1,
            &mut mingma1,
            &mut rone,
            isup1,
            &mut w2_,
        )?;
        vput_(work1, 0, w2_n, &w2_, &w2_o);
    }
    {
        let w2_n = (work2.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work2, 0, w2_n);
        let w2_o = w2_.clone();
        slar1v_tgk(
            rep,
            n,
            b1,
            bn,
            sigma2,
            d,
            l,
            ld,
            lld,
            eval2,
            gersch,
            z2,
            &mut ztz2,
            &mut mingma2,
            &mut rtwo,
            isup2,
            &mut w2_,
        )?;
        vput_(work2, 0, w2_n, &w2_, &w2_o);
    }
    {
        *ztz1_out = ztz1;
        *ztz2_out = ztz2;
        *mingma1_out = mingma1;
        *mingma2_out = mingma2;
        *rone_out = rone;
        *rtwo_out = rtwo;
        return Ok(());
    }

    *ztz1_out = ztz1;
    *ztz2_out = ztz2;
    *mingma1_out = mingma1;
    *mingma2_out = mingma2;
    *rone_out = rone;
    *rtwo_out = rtwo;
    Ok(())
}

/// Real Double Precision implementation of `dlar1v2_tgk`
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
pub fn dlar1v2_tgk(
    rep: char,
    n: i32,
    b1: i32,
    bn: i32,
    sigma1: f64,
    sigma2: f64,
    d: &Fa<f64>,
    l: &Fa<f64>,
    ld: &Fa<f64>,
    lld: &Fa<f64>,
    eval1: f64,
    eval2: f64,
    gersch: &Fa<f64>,
    mut z1: &mut Fa<f64>,
    mut z2: &mut Fa<f64>,
    ztz1_out: &mut f64,
    ztz2_out: &mut f64,
    mingma1_out: &mut f64,
    mingma2_out: &mut f64,
    rone_out: &mut i32,
    rtwo_out: &mut i32,
    mut isup1: &mut Fa<i32>,
    mut isup2: &mut Fa<i32>,
    mut work1: &mut Fa<f64>,
    mut work2: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut ztz1 = *ztz1_out;
    let mut ztz2 = *ztz2_out;
    let mut mingma1 = *mingma1_out;
    let mut mingma2 = *mingma2_out;
    let mut rone = *rone_out;
    let mut rtwo = *rtwo_out;
    let mut bad1: bool = false;
    let mut bad2: bool = false;
    let mut tgk: bool = false;
    let mut i: i32 = 0;
    let mut indp: i32 = 0;
    let mut inds: i32 = 0;
    let mut indumn: i32 = 0;
    let mut r1a: i32 = 0;
    let mut r1b: i32 = 0;
    let mut r2a: i32 = 0;
    let mut r2b: i32 = 0;
    let mut dma: f64 = zero;
    let mut dmb: f64 = zero;
    let mut dpa: f64 = zero;
    let mut dpb: f64 = zero;
    let mut eps: f64 = zero;
    let mut sa: f64 = zero;
    let mut sb: f64 = zero;
    let mut tmpa: f64 = zero;
    let mut tmpb: f64 = zero;
    tgk = lsame(rep, 'T');
    eps = dlamch(MachineParam::Precision);
    if (rone == 0) {
        r1a = b1;
        r2a = bn;
        'l40: {
            'l20: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (b1, bn, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if ((eval1 >= gersch[((2 * i) - 1)]) && (eval1 <= gersch[(2 * i)])) {
                            r1a = i;
                            break 'l20;
                        }

                        i += st_;
                    }
                }
                break 'l40;
            }

            {
                let (lo_, hi_, st_): (i32, i32, i32) = (bn, b1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if ((eval1 >= gersch[((2 * i) - 1)]) && (eval1 <= gersch[(2 * i)])) {
                        r2a = i;
                        break 'l40;
                    }

                    i += st_;
                }
            }
        }
    } else {
        r1a = rone;
        r2a = rone;
    }
    if (rtwo == 0) {
        r1b = b1;
        r2b = bn;
        'l80: {
            'l60: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (b1, bn, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if ((eval2 >= gersch[((2 * i) - 1)]) && (eval2 <= gersch[(2 * i)])) {
                            r1b = i;
                            break 'l60;
                        }

                        i += st_;
                    }
                }
                break 'l80;
            }

            {
                let (lo_, hi_, st_): (i32, i32, i32) = (bn, b1, -(1));
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if ((eval2 >= gersch[((2 * i) - 1)]) && (eval2 <= gersch[(2 * i)])) {
                        r2b = i;
                        break 'l80;
                    }

                    i += st_;
                }
            }
        }
    } else {
        r1b = rtwo;
        r2b = rtwo;
    }
    indumn = n;
    inds = ((2 * n) + 1);
    indp = ((3 * n) + 1);
    bad1 = false;
    bad2 = false;
    if tgk {
        dpa = (d[b1] - sigma1);
        work1[((inds + b1) - 1)] = dpa;
        if (dpa == zero) {
            bad1 = true;
        }
        dpb = (d[b1] - sigma2);
        work2[((inds + b1) - 1)] = dpb;
        if (dpb == zero) {
            bad2 = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (imax(r2a, r2b) - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i < r2a) {
                    work1[i] = (l[i] / dpa);
                    dpa = ((d[(i + 1)] - sigma1) - (work1[i] * l[i]));
                    work1[(inds + i)] = dpa;
                    if (dpa == zero) {
                        bad1 = true;
                    }
                }
                if (i < r2b) {
                    work2[i] = (l[i] / dpb);
                    dpb = ((d[(i + 1)] - sigma2) - (work2[i] * l[i]));
                    work2[(inds + i)] = dpb;
                    if (dpb == zero) {
                        bad2 = true;
                    }
                }

                i += st_;
            }
        }
    } else {
        if (b1 == 1) {
            work1[inds] = zero;
            work2[inds] = zero;
        } else {
            work1[inds] = lld[(b1 - 1)];
            work2[inds] = lld[(b1 - 1)];
        }
        sa = (work1[inds] - sigma1);
        sb = (work2[inds] - sigma2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (b1, (imax(r2a, r2b) - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i < r2a) {
                    dpa = (d[i] + sa);
                    work1[i] = (ld[i] / dpa);
                    work1[(inds + i)] = ((sa * work1[i]) * l[i]);
                    sa = (work1[(inds + i)] - sigma1);
                }
                if (i < r2b) {
                    dpb = (d[i] + sb);
                    work2[i] = (ld[i] / dpb);
                    work2[(inds + i)] = ((sb * work2[i]) * l[i]);
                    sb = (work2[(inds + i)] - sigma2);
                }

                i += st_;
            }
        }
        if !((sa > zero) || (sa < one)) {
            bad1 = true;
        }
        if !((sb > zero) || (sb < one)) {
            bad2 = true;
        }
    }
    if tgk {
        dma = (d[bn] - sigma1);
        work1[((indp + bn) - 1)] = zero;
        if (dma == zero) {
            bad1 = true;
        }
        dmb = (d[bn] - sigma2);
        work2[((indp + bn) - 1)] = zero;
        if (dmb == zero) {
            bad2 = true;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), imin(r1a, r1b), -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i >= r1a) {
                    work1[(indumn + i)] = (l[i] / dma);
                    dma = ((d[i] - sigma1) - (work1[(indumn + i)] * l[i]));
                    work1[((indp + i) - 1)] = (dma - (d[i] - sigma1));
                    if (dma == zero) {
                        bad1 = true;
                    }
                }
                if (i >= r1b) {
                    work2[(indumn + i)] = (l[i] / dmb);
                    dmb = ((d[i] - sigma2) - (work2[(indumn + i)] * l[i]));
                    work2[((indp + i) - 1)] = (dmb - (d[i] - sigma2));
                    if (dmb == zero) {
                        bad2 = true;
                    }
                }

                i += st_;
            }
        }
    } else {
        work1[((indp + bn) - 1)] = (d[bn] - sigma1);
        work2[((indp + bn) - 1)] = (d[bn] - sigma2);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((bn - 1), imin(r1a, r1b), -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i >= r1a) {
                    dma = (lld[i] + work1[(indp + i)]);
                    tmpa = (d[i] / dma);
                    work1[(indumn + i)] = (l[i] * tmpa);
                    work1[((indp + i) - 1)] = ((work1[(indp + i)] * tmpa) - sigma1);
                }
                if (i >= r1b) {
                    dmb = (lld[i] + work2[(indp + i)]);
                    tmpb = (d[i] / dmb);
                    work2[(indumn + i)] = (l[i] * tmpb);
                    work2[((indp + i) - 1)] = ((work2[(indp + i)] * tmpb) - sigma2);
                }

                i += st_;
            }
        }
        tmpa = work1[((indp + r1a) - 1)];
        tmpb = work2[((indp + r1b) - 1)];
        if !((tmpa > zero) || (tmpa < one)) {
            bad1 = true;
        }
        if !((tmpb > zero) || (tmpb < one)) {
            bad2 = true;
        }
    }
    'l300: {
        if (bad1 || bad2) {
            break 'l300;
        }
        mingma1 = (work1[((inds + r1a) - 1)] + work1[((indp + r1a) - 1)]);
        if (mingma1 == zero) {
            mingma1 = (eps * work1[((inds + r1a) - 1)]);
        }
        rone = r1a;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (r1a, (r2a - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmpa = (work1[(inds + i)] + work1[(indp + i)]);
                if (tmpa == zero) {
                    tmpa = (eps * work1[(inds + i)]);
                }
                if ((tmpa).abs() < (mingma1).abs()) {
                    mingma1 = tmpa;
                    rone = (i + 1);
                }

                i += st_;
            }
        }
        mingma2 = (work2[((inds + r1b) - 1)] + work2[((indp + r1b) - 1)]);
        if (mingma2 == zero) {
            mingma2 = (eps * work2[((inds + r1b) - 1)]);
        }
        rtwo = r1b;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (r1b, (r2b - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmpb = (work2[(inds + i)] + work2[(indp + i)]);
                if (tmpb == zero) {
                    tmpb = (eps * work2[(inds + i)]);
                }
                if ((tmpb).abs() < (mingma2).abs()) {
                    mingma2 = tmpb;
                    rtwo = (i + 1);
                }

                i += st_;
            }
        }
        isup1[1_i32] = b1;
        isup1[2_i32] = bn;
        isup2[1_i32] = b1;
        isup2[2_i32] = bn;
        z1[rone] = one;
        z2[rtwo] = one;
        ztz1 = one;
        ztz2 = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imax(rone, rtwo) - 1), b1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i < rone) {
                    z1[i] = -(work1[i] * z1[(i + 1)]);
                    ztz1 = (ztz1 + (z1[i] * z1[i]));
                }
                if (i < rtwo) {
                    z2[i] = -(work2[i] * z2[(i + 1)]);
                    ztz2 = (ztz2 + (z2[i] * z2[i]));
                }

                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((imin(rone, rtwo) + 1), bn, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i > rone) {
                    z1[i] = -(work1[((indumn + i) - 1)] * z1[(i - 1)]);
                    ztz1 = (ztz1 + (z1[i] * z1[i]));
                }
                if (i > rtwo) {
                    z2[i] = -(work2[((indumn + i) - 1)] * z2[(i - 1)]);
                    ztz2 = (ztz2 + (z2[i] * z2[i]));
                }

                i += st_;
            }
        }
        {
            *ztz1_out = ztz1;
            *ztz2_out = ztz2;
            *mingma1_out = mingma1;
            *mingma2_out = mingma2;
            *rone_out = rone;
            *rtwo_out = rtwo;
            return Ok(());
        }
    }

    {
        let w2_n = (work1.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work1, 0, w2_n);
        let w2_o = w2_.clone();
        dlar1v_tgk(
            rep,
            n,
            b1,
            bn,
            sigma1,
            d,
            l,
            ld,
            lld,
            eval1,
            gersch,
            z1,
            &mut ztz1,
            &mut mingma1,
            &mut rone,
            isup1,
            &mut w2_,
        )?;
        vput_(work1, 0, w2_n, &w2_, &w2_o);
    }
    {
        let w2_n = (work2.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work2, 0, w2_n);
        let w2_o = w2_.clone();
        dlar1v_tgk(
            rep,
            n,
            b1,
            bn,
            sigma2,
            d,
            l,
            ld,
            lld,
            eval2,
            gersch,
            z2,
            &mut ztz2,
            &mut mingma2,
            &mut rtwo,
            isup2,
            &mut w2_,
        )?;
        vput_(work2, 0, w2_n, &w2_, &w2_o);
    }
    {
        *ztz1_out = ztz1;
        *ztz2_out = ztz2;
        *mingma1_out = mingma1;
        *mingma2_out = mingma2;
        *rone_out = rone;
        *rtwo_out = rtwo;
        return Ok(());
    }

    *ztz1_out = ztz1;
    *ztz2_out = ztz2;
    *mingma1_out = mingma1;
    *mingma2_out = mingma2;
    *rone_out = rone;
    *rtwo_out = rtwo;
    Ok(())
}

/// Real Single Precision implementation of `slarrbtgk_sturm_slow`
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
pub fn slarrbtgk_sturm_slow(
    n: i32,
    d: &Fa<f32>,
    lld: &Fa<f32>,
    x: f32,
    cnt_out: &mut i32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut cnt = *cnt_out;
    let mut j: i32 = 0;
    let mut dplus: f32 = zero;
    let mut s: f32 = zero;
    let mut tmp: f32 = zero;
    cnt = 0;
    s = -(x);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            dplus = (d[j] + s);
            if (dplus < zero) {
                cnt = (cnt + 1);
            }
            tmp = (lld[j] / dplus);
            if (tmp == zero) {
                s = (lld[j] - x);
            } else {
                s = ((s * tmp) - x);
            }

            j += st_;
        }
    }
    dplus = (d[n] + s);
    if (dplus < zero) {
        cnt = (cnt + 1);
    }
    {
        *cnt_out = cnt;
        return Ok(());
    }

    *cnt_out = cnt;
    Ok(())
}

/// Real Double Precision implementation of `dlarrbtgk_sturm_slow`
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
pub fn dlarrbtgk_sturm_slow(
    n: i32,
    d: &Fa<f64>,
    lld: &Fa<f64>,
    x: f64,
    cnt_out: &mut i32,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut cnt = *cnt_out;
    let mut j: i32 = 0;
    let mut dplus: f64 = zero;
    let mut s: f64 = zero;
    let mut tmp: f64 = zero;
    cnt = 0;
    s = -(x);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            dplus = (d[j] + s);
            if (dplus < zero) {
                cnt = (cnt + 1);
            }
            tmp = (lld[j] / dplus);
            if (tmp == zero) {
                s = (lld[j] - x);
            } else {
                s = ((s * tmp) - x);
            }

            j += st_;
        }
    }
    dplus = (d[n] + s);
    if (dplus < zero) {
        cnt = (cnt + 1);
    }
    {
        *cnt_out = cnt;
        return Ok(());
    }

    *cnt_out = cnt;
    Ok(())
}

/// Real Single Precision implementation of `slarrbtgk_sturm4`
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
pub fn slarrbtgk_sturm4(
    n: i32,
    d: &Fa<f32>,
    lld: &Fa<f32>,
    nb: i32,
    x: &Fa<f32>,
    mut cnt: &mut Fa<i32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut c1: i32 = 0;
    let mut c2: i32 = 0;
    let mut c3: i32 = 0;
    let mut c4: i32 = 0;
    let mut j: i32 = 0;
    let mut dp1: f32 = zero;
    let mut dp2: f32 = zero;
    let mut dp3: f32 = zero;
    let mut dp4: f32 = zero;
    let mut s1: f32 = zero;
    let mut s2: f32 = zero;
    let mut s3: f32 = zero;
    let mut s4: f32 = zero;
    c1 = 0;
    s1 = -(x[1_i32]);
    if (nb == 1) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        cnt[1_i32] = c1;
    } else if (nb == 2) {
        c2 = 0;
        s2 = -(x[2_i32]);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                dp2 = (d[j] + s2);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                s2 = (((s2 * lld[j]) / dp2) - x[2_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }
                if (dp2 < zero) {
                    c2 = (c2 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        dp2 = (d[n] + s2);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        if (dp2 < zero) {
            c2 = (c2 + 1);
        }
        cnt[1_i32] = c1;
        cnt[2_i32] = c2;
    } else if (nb == 3) {
        c2 = 0;
        c3 = 0;
        s2 = -(x[2_i32]);
        s3 = -(x[3_i32]);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                dp2 = (d[j] + s2);
                dp3 = (d[j] + s3);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                s2 = (((s2 * lld[j]) / dp2) - x[2_i32]);
                s3 = (((s3 * lld[j]) / dp3) - x[3_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }
                if (dp2 < zero) {
                    c2 = (c2 + 1);
                }
                if (dp3 < zero) {
                    c3 = (c3 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        dp2 = (d[n] + s2);
        dp3 = (d[n] + s3);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        if (dp2 < zero) {
            c2 = (c2 + 1);
        }
        if (dp3 < zero) {
            c3 = (c3 + 1);
        }
        cnt[1_i32] = c1;
        cnt[2_i32] = c2;
        cnt[3_i32] = c3;
    } else {
        c2 = 0;
        c3 = 0;
        c4 = 0;
        s2 = -(x[2_i32]);
        s3 = -(x[3_i32]);
        s4 = -(x[4_i32]);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                dp2 = (d[j] + s2);
                dp3 = (d[j] + s3);
                dp4 = (d[j] + s4);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                s2 = (((s2 * lld[j]) / dp2) - x[2_i32]);
                s3 = (((s3 * lld[j]) / dp3) - x[3_i32]);
                s4 = (((s4 * lld[j]) / dp4) - x[4_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }
                if (dp2 < zero) {
                    c2 = (c2 + 1);
                }
                if (dp3 < zero) {
                    c3 = (c3 + 1);
                }
                if (dp4 < zero) {
                    c4 = (c4 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        dp2 = (d[n] + s2);
        dp3 = (d[n] + s3);
        dp4 = (d[n] + s4);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        if (dp2 < zero) {
            c2 = (c2 + 1);
        }
        if (dp3 < zero) {
            c3 = (c3 + 1);
        }
        if (dp4 < zero) {
            c4 = (c4 + 1);
        }
        cnt[1_i32] = c1;
        cnt[2_i32] = c2;
        cnt[3_i32] = c3;
        cnt[4_i32] = c4;
    }
    if !((s1 > zero) || (s1 < one)) {
        {
            let mut t1_ = cnt[1_i32];
            slarrbtgk_sturm_slow(n, d, lld, x[1_i32], &mut t1_)?;
            cnt[1_i32] = t1_;
        }
    }
    if (nb >= 2) {
        if !((s2 > zero) || (s2 < one)) {
            {
                let mut t1_ = cnt[2_i32];
                slarrbtgk_sturm_slow(n, d, lld, x[2_i32], &mut t1_)?;
                cnt[2_i32] = t1_;
            }
        }
    }
    if (nb >= 3) {
        if !((s3 > zero) || (s3 < one)) {
            {
                let mut t1_ = cnt[3_i32];
                slarrbtgk_sturm_slow(n, d, lld, x[3_i32], &mut t1_)?;
                cnt[3_i32] = t1_;
            }
        }
    }
    if (nb >= 4) {
        if !((s4 > zero) || (s4 < one)) {
            {
                let mut t1_ = cnt[4_i32];
                slarrbtgk_sturm_slow(n, d, lld, x[4_i32], &mut t1_)?;
                cnt[4_i32] = t1_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dlarrbtgk_sturm4`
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
pub fn dlarrbtgk_sturm4(
    n: i32,
    d: &Fa<f64>,
    lld: &Fa<f64>,
    nb: i32,
    x: &Fa<f64>,
    mut cnt: &mut Fa<i32>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut c1: i32 = 0;
    let mut c2: i32 = 0;
    let mut c3: i32 = 0;
    let mut c4: i32 = 0;
    let mut j: i32 = 0;
    let mut dp1: f64 = zero;
    let mut dp2: f64 = zero;
    let mut dp3: f64 = zero;
    let mut dp4: f64 = zero;
    let mut s1: f64 = zero;
    let mut s2: f64 = zero;
    let mut s3: f64 = zero;
    let mut s4: f64 = zero;
    c1 = 0;
    s1 = -(x[1_i32]);
    if (nb == 1) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        cnt[1_i32] = c1;
    } else if (nb == 2) {
        c2 = 0;
        s2 = -(x[2_i32]);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                dp2 = (d[j] + s2);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                s2 = (((s2 * lld[j]) / dp2) - x[2_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }
                if (dp2 < zero) {
                    c2 = (c2 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        dp2 = (d[n] + s2);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        if (dp2 < zero) {
            c2 = (c2 + 1);
        }
        cnt[1_i32] = c1;
        cnt[2_i32] = c2;
    } else if (nb == 3) {
        c2 = 0;
        c3 = 0;
        s2 = -(x[2_i32]);
        s3 = -(x[3_i32]);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                dp2 = (d[j] + s2);
                dp3 = (d[j] + s3);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                s2 = (((s2 * lld[j]) / dp2) - x[2_i32]);
                s3 = (((s3 * lld[j]) / dp3) - x[3_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }
                if (dp2 < zero) {
                    c2 = (c2 + 1);
                }
                if (dp3 < zero) {
                    c3 = (c3 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        dp2 = (d[n] + s2);
        dp3 = (d[n] + s3);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        if (dp2 < zero) {
            c2 = (c2 + 1);
        }
        if (dp3 < zero) {
            c3 = (c3 + 1);
        }
        cnt[1_i32] = c1;
        cnt[2_i32] = c2;
        cnt[3_i32] = c3;
    } else {
        c2 = 0;
        c3 = 0;
        c4 = 0;
        s2 = -(x[2_i32]);
        s3 = -(x[3_i32]);
        s4 = -(x[4_i32]);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                dp1 = (d[j] + s1);
                dp2 = (d[j] + s2);
                dp3 = (d[j] + s3);
                dp4 = (d[j] + s4);
                s1 = (((s1 * lld[j]) / dp1) - x[1_i32]);
                s2 = (((s2 * lld[j]) / dp2) - x[2_i32]);
                s3 = (((s3 * lld[j]) / dp3) - x[3_i32]);
                s4 = (((s4 * lld[j]) / dp4) - x[4_i32]);
                if (dp1 < zero) {
                    c1 = (c1 + 1);
                }
                if (dp2 < zero) {
                    c2 = (c2 + 1);
                }
                if (dp3 < zero) {
                    c3 = (c3 + 1);
                }
                if (dp4 < zero) {
                    c4 = (c4 + 1);
                }

                j += st_;
            }
        }
        dp1 = (d[n] + s1);
        dp2 = (d[n] + s2);
        dp3 = (d[n] + s3);
        dp4 = (d[n] + s4);
        if (dp1 < zero) {
            c1 = (c1 + 1);
        }
        if (dp2 < zero) {
            c2 = (c2 + 1);
        }
        if (dp3 < zero) {
            c3 = (c3 + 1);
        }
        if (dp4 < zero) {
            c4 = (c4 + 1);
        }
        cnt[1_i32] = c1;
        cnt[2_i32] = c2;
        cnt[3_i32] = c3;
        cnt[4_i32] = c4;
    }
    if !((s1 > zero) || (s1 < one)) {
        {
            let mut t1_ = cnt[1_i32];
            dlarrbtgk_sturm_slow(n, d, lld, x[1_i32], &mut t1_)?;
            cnt[1_i32] = t1_;
        }
    }
    if (nb >= 2) {
        if !((s2 > zero) || (s2 < one)) {
            {
                let mut t1_ = cnt[2_i32];
                dlarrbtgk_sturm_slow(n, d, lld, x[2_i32], &mut t1_)?;
                cnt[2_i32] = t1_;
            }
        }
    }
    if (nb >= 3) {
        if !((s3 > zero) || (s3 < one)) {
            {
                let mut t1_ = cnt[3_i32];
                dlarrbtgk_sturm_slow(n, d, lld, x[3_i32], &mut t1_)?;
                cnt[3_i32] = t1_;
            }
        }
    }
    if (nb >= 4) {
        if !((s4 > zero) || (s4 < one)) {
            {
                let mut t1_ = cnt[4_i32];
                dlarrbtgk_sturm_slow(n, d, lld, x[4_i32], &mut t1_)?;
                cnt[4_i32] = t1_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Single Precision implementation of `slarrb_tgk`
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
pub fn slarrb_tgk(
    n: i32,
    d: &Fa<f32>,
    l: &Fa<f32>,
    ld: &Fa<f32>,
    lld: &Fa<f32>,
    ifirst: i32,
    ilast: i32,
    rtol1: f32,
    rtol2: f32,
    offset: i32,
    mut w: &mut Fa<f32>,
    mut wgap: &mut Fa<f32>,
    mut werr: &mut Fa<f32>,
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
    let mut b: i32 = 0;
    let mut bafter: i32 = 0;
    let mut cnt: i32 = 0;
    let mut i: i32 = 0;
    let mut ii: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut iter: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut kk: i32 = 0;
    let mut nb: i32 = 0;
    let mut next: i32 = 0;
    let mut nexp: i32 = 0;
    let mut nleft: i32 = 0;
    let mut nint: i32 = 0;
    let mut nright: i32 = 0;
    let mut olnint: i32 = 0;
    let mut p: i32 = 0;
    let mut prev: i32 = 0;
    let mut dplus: f32 = zero;
    let mut eps: f32 = zero;
    let mut error: f32 = zero;
    let mut fac: f32 = zero;
    let mut gap: f32 = zero;
    let mut left: f32 = zero;
    let mut mid: f32 = zero;
    let mut right: f32 = zero;
    let mut ovfl: f32 = zero;
    let mut s: f32 = zero;
    let mut tmp: f32 = zero;
    let mut width: f32 = zero;
    let mut bcnt_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bcnt = &mut bcnt_s;
    let mut bi_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bi = &mut bi_s;
    let mut bnext_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bnext = &mut bnext_s;
    let mut bnrght_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bnrght = &mut bnrght_s;
    let mut bmid_s: Fa<f32> = FortranArray::new(&vec![zero; (4) as usize], &[(4) as usize]);
    let bmid = &mut bmid_s;
    info = 0;
    eps = slamch(MachineParam::Precision);
    ovfl = slamch(MachineParam::OverflowThreshold);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    i1 = ifirst;
    i2 = ifirst;
    prev = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            ii = (i - offset);
            if (i == ifirst) {
                gap = wgap[ii];
            } else if (i == ilast) {
                gap = wgap[(ii - 1)];
            } else {
                gap = fmin(wgap[(ii - 1)], wgap[ii]);
            }
            error = werr[ii];
            k = (2 * i);
            iwork[(k - 1)] = 1;
            i2 = i;

            i += st_;
        }
    }
    i = i1;
    nint = 0;
    'l30: loop {
        if (i <= i2) {
            ii = (i - offset);
            if (iwork[((2 * i) - 1)] == 1) {
                fac = one;
                nexp = 0;
                left = (w[ii] - werr[ii]);
                'l40: loop {
                    if ((i > i1) && (left <= right)) {
                        left = right;
                        cnt = (i - 1);
                    } else {
                        s = -(left);
                        cnt = 0;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                dplus = (d[j] + s);
                                s = (((s * lld[j]) / dplus) - left);
                                if (dplus < zero) {
                                    cnt = (cnt + 1);
                                }

                                j += st_;
                            }
                        }
                        dplus = (d[n] + s);
                        if (dplus < zero) {
                            cnt = (cnt + 1);
                        }
                        if !((s > zero) || (s < one)) {
                            cnt = 0;
                            s = -(left);
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    dplus = (d[j] + s);
                                    if (dplus < zero) {
                                        cnt = (cnt + 1);
                                    }
                                    tmp = (lld[j] / dplus);
                                    if (tmp == zero) {
                                        s = (lld[j] - left);
                                    } else {
                                        s = ((s * tmp) - left);
                                    }

                                    j += st_;
                                }
                            }
                            dplus = (d[n] + s);
                            if (dplus < zero) {
                                cnt = (cnt + 1);
                            }
                        }
                        if (cnt > (i - 1)) {
                            tmp = (left - (werr[ii] * fac));
                            if !((tmp < left) && ((tmp).abs() <= ovfl)) {
                                info = 1;
                                {
                                    return Ok(info);
                                }
                            }
                            nexp = (nexp + 1);
                            if (nexp > 256) {
                                info = 2;
                                {
                                    return Ok(info);
                                }
                            }
                            left = tmp;
                            fac = (lit(2.0) * fac);
                            continue 'l40;
                        }
                    }
                    break 'l40;
                }
                nleft = (cnt + 1);
                i1 = imin(i1, nleft);
                fac = one;
                nexp = 0;
                right = (w[ii] + werr[ii]);
                'l60: loop {
                    s = -(right);
                    cnt = 0;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            dplus = (d[j] + s);
                            s = (((s * lld[j]) / dplus) - right);
                            if (dplus < zero) {
                                cnt = (cnt + 1);
                            }

                            j += st_;
                        }
                    }
                    dplus = (d[n] + s);
                    if (dplus < zero) {
                        cnt = (cnt + 1);
                    }
                    if !((s > zero) || (s < one)) {
                        cnt = 0;
                        s = -(right);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                dplus = (d[j] + s);
                                if (dplus < zero) {
                                    cnt = (cnt + 1);
                                }
                                tmp = (lld[j] / dplus);
                                if (tmp == zero) {
                                    s = (lld[j] - right);
                                } else {
                                    s = ((s * tmp) - right);
                                }

                                j += st_;
                            }
                        }
                        dplus = (d[n] + s);
                        if (dplus < zero) {
                            cnt = (cnt + 1);
                        }
                    }
                    if (cnt < i) {
                        tmp = (right + (werr[ii] * fac));
                        if !((tmp > right) && ((tmp).abs() <= ovfl)) {
                            info = 1;
                            {
                                return Ok(info);
                            }
                        }
                        nexp = (nexp + 1);
                        if (nexp > 256) {
                            info = 2;
                            {
                                return Ok(info);
                            }
                        }
                        right = tmp;
                        fac = (lit(2.0) * fac);
                        continue 'l60;
                    }
                    break 'l60;
                }
                cnt = imin(cnt, i2);
                nint = (nint + 1);
                k = (2 * nleft);
                work[(k - 1)] = left;
                work[k] = right;
                i = (cnt + 1);
                iwork[(k - 1)] = i;
                iwork[k] = cnt;
                if (prev != (nleft - 1)) {
                    work[(k - 2)] = left;
                }
                prev = nleft;
            } else {
                right = work[(2 * i)];
                iwork[(k - 1)] = (iwork[(k - 1)] + 1);
                prev = i;
                i = (i + 1);
            }
            continue 'l30;
        }
        break 'l30;
    }
    if ((i <= n) && (iwork[((2 * i) - 1)] != -(1))) {
        work[((2 * i) - 1)] = work[(2 * prev)];
    }
    iter = 0;
    'l80: loop {
        iter = (iter + 1);
        if (iter > 256) {
            info = 3;
            {
                return Ok(info);
            }
        }
        prev = (i1 - 1);
        olnint = nint;
        i = i1;
        p = 1;
        'l85: loop {
            nb = imin(4, ((olnint - p) + 1));
            bafter = i;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nb, 1);
                b = lo_;
                while (st_ > 0 && b <= hi_) || (st_ < 0 && b >= hi_) {
                    bi[b] = bafter;
                    k = (2 * bafter);
                    bmid[b] = (lit(0.5) * (work[(k - 1)] + work[k]));
                    bnext[b] = iwork[(k - 1)];
                    bnrght[b] = iwork[k];
                    bafter = bnext[b];

                    b += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nb, 1);
                b = lo_;
                while (st_ > 0 && b <= hi_) || (st_ < 0 && b >= hi_) {
                    {
                        let mut t1_ = bcnt[b];
                        slarrbtgk_sturm_slow(n, d, lld, bmid[b], &mut t1_)?;
                        bcnt[b] = t1_;
                    }

                    b += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nb, 1);
                b = lo_;
                while (st_ > 0 && b <= hi_) || (st_ < 0 && b >= hi_) {
                    i = bi[b];
                    k = (2 * i);
                    left = work[(k - 1)];
                    right = work[k];
                    next = bnext[b];
                    nright = bnrght[b];
                    mid = bmid[b];
                    width = (right - mid);
                    tmp = fmax((left).abs(), (right).abs());
                    gap = zero;
                    if (i == nright) {
                        if ((prev > 0) && (next <= n)) {
                            gap = fmin((left - work[(k - 2)]), (work[(k + 1)] - right));
                        } else if (prev > 0) {
                            gap = (left - work[(k - 2)]);
                        } else if (next <= n) {
                            gap = (work[(k + 1)] - right);
                        }
                    }
                    'l100: {
                        if (width < fmax((rtol1 * gap), (rtol2 * tmp))) {
                            nint = (nint - 1);
                            iwork[(k - 1)] = 0;
                            kk = k;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), nright, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    kk = (kk + 2);
                                    iwork[(kk - 1)] = 0;
                                    work[(kk - 1)] = left;
                                    work[kk] = right;
                                    wgap[((j - 1) - offset)] = zero;
                                    j += st_;
                                }
                            }
                            if (i1 == i) {
                                i1 = next;
                            } else {
                                iwork[((2 * prev) - 1)] = next;
                            }
                            i = next;
                            break 'l100;
                        }
                        prev = i;
                        cnt = bcnt[b];
                        cnt = imax((i - 1), imin(nright, cnt));
                        if (cnt == (i - 1)) {
                            work[(k - 1)] = mid;
                        } else if (cnt == nright) {
                            work[k] = mid;
                        } else {
                            iwork[k] = cnt;
                            cnt = (cnt + 1);
                            iwork[(k - 1)] = cnt;
                            kk = (2 * cnt);
                            iwork[(kk - 1)] = next;
                            iwork[kk] = nright;
                            work[k] = mid;
                            work[(kk - 1)] = mid;
                            work[kk] = right;
                            prev = cnt;
                            if ((cnt - 1) > i) {
                                work[(kk - 2)] = mid;
                            }
                            if ((cnt > ifirst) && (cnt <= ilast)) {
                                nint = (nint + 1);
                            } else if (cnt <= ifirst) {
                                i1 = cnt;
                            }
                        }
                        i = next;
                    }

                    b += st_;
                }
            }
            i = bafter;
            p = (p + nb);
            if (p <= olnint) {
                continue 'l85;
            }
            break 'l85;
        }
        if (nint > 0) {
            continue 'l80;
        }
        break 'l80;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            k = (2 * i);
            ii = (i - offset);
            if (iwork[(k - 1)] != -(1)) {
                w[ii] = (lit(0.5) * (work[(k - 1)] + work[k]));
                werr[ii] = (work[k] - w[ii]);
                if (i != ilast) {
                    wgap[ii] = (work[(k + 1)] - work[k]);
                }
            }

            i += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlarrb_tgk`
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
pub fn dlarrb_tgk(
    n: i32,
    d: &Fa<f64>,
    l: &Fa<f64>,
    ld: &Fa<f64>,
    lld: &Fa<f64>,
    ifirst: i32,
    ilast: i32,
    rtol1: f64,
    rtol2: f64,
    offset: i32,
    mut w: &mut Fa<f64>,
    mut wgap: &mut Fa<f64>,
    mut werr: &mut Fa<f64>,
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
    let mut b: i32 = 0;
    let mut bafter: i32 = 0;
    let mut cnt: i32 = 0;
    let mut i: i32 = 0;
    let mut ii: i32 = 0;
    let mut i1: i32 = 0;
    let mut i2: i32 = 0;
    let mut iter: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut kk: i32 = 0;
    let mut nb: i32 = 0;
    let mut next: i32 = 0;
    let mut nexp: i32 = 0;
    let mut nleft: i32 = 0;
    let mut nint: i32 = 0;
    let mut nright: i32 = 0;
    let mut olnint: i32 = 0;
    let mut p: i32 = 0;
    let mut prev: i32 = 0;
    let mut dplus: f64 = zero;
    let mut eps: f64 = zero;
    let mut error: f64 = zero;
    let mut fac: f64 = zero;
    let mut gap: f64 = zero;
    let mut left: f64 = zero;
    let mut mid: f64 = zero;
    let mut right: f64 = zero;
    let mut ovfl: f64 = zero;
    let mut s: f64 = zero;
    let mut tmp: f64 = zero;
    let mut width: f64 = zero;
    let mut bcnt_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bcnt = &mut bcnt_s;
    let mut bi_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bi = &mut bi_s;
    let mut bnext_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bnext = &mut bnext_s;
    let mut bnrght_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let bnrght = &mut bnrght_s;
    let mut bmid_s: Fa<f64> = FortranArray::new(&vec![zero; (4) as usize], &[(4) as usize]);
    let bmid = &mut bmid_s;
    info = 0;
    eps = dlamch(MachineParam::Precision);
    ovfl = dlamch(MachineParam::OverflowThreshold);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    i1 = ifirst;
    i2 = ifirst;
    prev = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            ii = (i - offset);
            if (i == ifirst) {
                gap = wgap[ii];
            } else if (i == ilast) {
                gap = wgap[(ii - 1)];
            } else {
                gap = fmin(wgap[(ii - 1)], wgap[ii]);
            }
            error = werr[ii];
            k = (2 * i);
            iwork[(k - 1)] = 1;
            i2 = i;

            i += st_;
        }
    }
    i = i1;
    nint = 0;
    'l30: loop {
        if (i <= i2) {
            ii = (i - offset);
            if (iwork[((2 * i) - 1)] == 1) {
                fac = one;
                nexp = 0;
                left = (w[ii] - werr[ii]);
                'l40: loop {
                    if ((i > i1) && (left <= right)) {
                        left = right;
                        cnt = (i - 1);
                    } else {
                        s = -(left);
                        cnt = 0;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                dplus = (d[j] + s);
                                s = (((s * lld[j]) / dplus) - left);
                                if (dplus < zero) {
                                    cnt = (cnt + 1);
                                }

                                j += st_;
                            }
                        }
                        dplus = (d[n] + s);
                        if (dplus < zero) {
                            cnt = (cnt + 1);
                        }
                        if !((s > zero) || (s < one)) {
                            cnt = 0;
                            s = -(left);
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    dplus = (d[j] + s);
                                    if (dplus < zero) {
                                        cnt = (cnt + 1);
                                    }
                                    tmp = (lld[j] / dplus);
                                    if (tmp == zero) {
                                        s = (lld[j] - left);
                                    } else {
                                        s = ((s * tmp) - left);
                                    }

                                    j += st_;
                                }
                            }
                            dplus = (d[n] + s);
                            if (dplus < zero) {
                                cnt = (cnt + 1);
                            }
                        }
                        if (cnt > (i - 1)) {
                            tmp = (left - (werr[ii] * fac));
                            if !((tmp < left) && ((tmp).abs() <= ovfl)) {
                                info = 1;
                                {
                                    return Ok(info);
                                }
                            }
                            nexp = (nexp + 1);
                            if (nexp > 256) {
                                info = 2;
                                {
                                    return Ok(info);
                                }
                            }
                            left = tmp;
                            fac = (lit(2.0) * fac);
                            continue 'l40;
                        }
                    }
                    break 'l40;
                }
                nleft = (cnt + 1);
                i1 = imin(i1, nleft);
                fac = one;
                nexp = 0;
                right = (w[ii] + werr[ii]);
                'l60: loop {
                    s = -(right);
                    cnt = 0;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            dplus = (d[j] + s);
                            s = (((s * lld[j]) / dplus) - right);
                            if (dplus < zero) {
                                cnt = (cnt + 1);
                            }

                            j += st_;
                        }
                    }
                    dplus = (d[n] + s);
                    if (dplus < zero) {
                        cnt = (cnt + 1);
                    }
                    if !((s > zero) || (s < one)) {
                        cnt = 0;
                        s = -(right);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                dplus = (d[j] + s);
                                if (dplus < zero) {
                                    cnt = (cnt + 1);
                                }
                                tmp = (lld[j] / dplus);
                                if (tmp == zero) {
                                    s = (lld[j] - right);
                                } else {
                                    s = ((s * tmp) - right);
                                }

                                j += st_;
                            }
                        }
                        dplus = (d[n] + s);
                        if (dplus < zero) {
                            cnt = (cnt + 1);
                        }
                    }
                    if (cnt < i) {
                        tmp = (right + (werr[ii] * fac));
                        if !((tmp > right) && ((tmp).abs() <= ovfl)) {
                            info = 1;
                            {
                                return Ok(info);
                            }
                        }
                        nexp = (nexp + 1);
                        if (nexp > 256) {
                            info = 2;
                            {
                                return Ok(info);
                            }
                        }
                        right = tmp;
                        fac = (lit(2.0) * fac);
                        continue 'l60;
                    }
                    break 'l60;
                }
                cnt = imin(cnt, i2);
                nint = (nint + 1);
                k = (2 * nleft);
                work[(k - 1)] = left;
                work[k] = right;
                i = (cnt + 1);
                iwork[(k - 1)] = i;
                iwork[k] = cnt;
                if (prev != (nleft - 1)) {
                    work[(k - 2)] = left;
                }
                prev = nleft;
            } else {
                right = work[(2 * i)];
                iwork[(k - 1)] = (iwork[(k - 1)] + 1);
                prev = i;
                i = (i + 1);
            }
            continue 'l30;
        }
        break 'l30;
    }
    if ((i <= n) && (iwork[((2 * i) - 1)] != -(1))) {
        work[((2 * i) - 1)] = work[(2 * prev)];
    }
    iter = 0;
    'l80: loop {
        iter = (iter + 1);
        if (iter > 256) {
            info = 3;
            {
                return Ok(info);
            }
        }
        prev = (i1 - 1);
        olnint = nint;
        i = i1;
        p = 1;
        'l85: loop {
            nb = imin(4, ((olnint - p) + 1));
            bafter = i;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nb, 1);
                b = lo_;
                while (st_ > 0 && b <= hi_) || (st_ < 0 && b >= hi_) {
                    bi[b] = bafter;
                    k = (2 * bafter);
                    bmid[b] = (lit(0.5) * (work[(k - 1)] + work[k]));
                    bnext[b] = iwork[(k - 1)];
                    bnrght[b] = iwork[k];
                    bafter = bnext[b];

                    b += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nb, 1);
                b = lo_;
                while (st_ > 0 && b <= hi_) || (st_ < 0 && b >= hi_) {
                    {
                        let mut t1_ = bcnt[b];
                        dlarrbtgk_sturm_slow(n, d, lld, bmid[b], &mut t1_)?;
                        bcnt[b] = t1_;
                    }

                    b += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nb, 1);
                b = lo_;
                while (st_ > 0 && b <= hi_) || (st_ < 0 && b >= hi_) {
                    i = bi[b];
                    k = (2 * i);
                    left = work[(k - 1)];
                    right = work[k];
                    next = bnext[b];
                    nright = bnrght[b];
                    mid = bmid[b];
                    width = (right - mid);
                    tmp = fmax((left).abs(), (right).abs());
                    gap = zero;
                    if (i == nright) {
                        if ((prev > 0) && (next <= n)) {
                            gap = fmin((left - work[(k - 2)]), (work[(k + 1)] - right));
                        } else if (prev > 0) {
                            gap = (left - work[(k - 2)]);
                        } else if (next <= n) {
                            gap = (work[(k + 1)] - right);
                        }
                    }
                    'l100: {
                        if (width < fmax((rtol1 * gap), (rtol2 * tmp))) {
                            nint = (nint - 1);
                            iwork[(k - 1)] = 0;
                            kk = k;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), nright, 1);
                                j = lo_;
                                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                    kk = (kk + 2);
                                    iwork[(kk - 1)] = 0;
                                    work[(kk - 1)] = left;
                                    work[kk] = right;
                                    wgap[((j - 1) - offset)] = zero;
                                    j += st_;
                                }
                            }
                            if (i1 == i) {
                                i1 = next;
                            } else {
                                iwork[((2 * prev) - 1)] = next;
                            }
                            i = next;
                            break 'l100;
                        }
                        prev = i;
                        cnt = bcnt[b];
                        cnt = imax((i - 1), imin(nright, cnt));
                        if (cnt == (i - 1)) {
                            work[(k - 1)] = mid;
                        } else if (cnt == nright) {
                            work[k] = mid;
                        } else {
                            iwork[k] = cnt;
                            cnt = (cnt + 1);
                            iwork[(k - 1)] = cnt;
                            kk = (2 * cnt);
                            iwork[(kk - 1)] = next;
                            iwork[kk] = nright;
                            work[k] = mid;
                            work[(kk - 1)] = mid;
                            work[kk] = right;
                            prev = cnt;
                            if ((cnt - 1) > i) {
                                work[(kk - 2)] = mid;
                            }
                            if ((cnt > ifirst) && (cnt <= ilast)) {
                                nint = (nint + 1);
                            } else if (cnt <= ifirst) {
                                i1 = cnt;
                            }
                        }
                        i = next;
                    }

                    b += st_;
                }
            }
            i = bafter;
            p = (p + nb);
            if (p <= olnint) {
                continue 'l85;
            }
            break 'l85;
        }
        if (nint > 0) {
            continue 'l80;
        }
        break 'l80;
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, ilast, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            k = (2 * i);
            ii = (i - offset);
            if (iwork[(k - 1)] != -(1)) {
                w[ii] = (lit(0.5) * (work[(k - 1)] + work[k]));
                werr[ii] = (work[k] - w[ii]);
                if (i != ilast) {
                    wgap[ii] = (work[(k + 1)] - work[k]);
                }
            }

            i += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Single Precision implementation of `slarrf_tgk`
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
pub fn slarrf_tgk(
    rep: char,
    n: i32,
    d: &Fa<f32>,
    l: &Fa<f32>,
    ld: &Fa<f32>,
    lld: &Fa<f32>,
    ifirst: i32,
    ilast: i32,
    w: &Fa<f32>,
    sigma_out: &mut f32,
    mut dplus: &mut Fa<f32>,
    mut lplus: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iseed: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut sigma = *sigma_out;
    let mut info: i32 = 0;
    let mut tgk: bool = false;
    let mut degen: bool = false;
    let mut i: i32 = 0;
    let mut ntry: i32 = 0;
    let mut delta: f32 = zero;
    let mut dmax1: f32 = zero;
    let mut dmax2: f32 = zero;
    let mut eps: f32 = zero;
    let mut s: f32 = zero;
    let mut tmp: f32 = zero;
    let mut pert: f32 = zero;
    info = 0;
    if !(lsame(rep, 'L') || lsame(rep, 'T')) {
        info = -(1);
        {
            *sigma_out = sigma;
            return Ok(info);
        }
    }
    tgk = lsame(rep, 'T');
    eps = slamch(MachineParam::Precision);
    sigma = w[ifirst];
    delta = (lit(2.0) * eps);
    ntry = 0;
    'l10: loop {
        if tgk {
            dplus[1_i32] = (d[1_i32] - sigma);
            dmax1 = (dplus[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    lplus[i] = (l[i] / dplus[i]);
                    dplus[(i + 1)] = ((d[(i + 1)] - sigma) - (lplus[i] * l[i]));
                    dmax1 = fmax(dmax1, (dplus[(i + 1)]).abs());

                    i += st_;
                }
            }
        } else {
            s = -(sigma);
            dplus[1_i32] = (d[1_i32] + s);
            dmax1 = (dplus[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    lplus[i] = (ld[i] / dplus[i]);
                    s = (((s * lplus[i]) * l[i]) - sigma);
                    dplus[(i + 1)] = (d[(i + 1)] + s);
                    dmax1 = fmax(dmax1, (dplus[(i + 1)]).abs());

                    i += st_;
                }
            }
        }
        if ((dmax1 * zero) != zero) {
            ntry = (ntry + 1);
            if (ntry > 10) {
                info = 1;
                {
                    *sigma_out = sigma;
                    return Ok(info);
                }
            }
            sigma = (sigma - (((sigma).abs() + one) * delta));
            delta = (lit(2.0) * delta);
            continue 'l10;
        }
        break 'l10;
    }
    tmp = w[ilast];
    delta = (lit(2.0) * eps);
    ntry = 0;
    'l30: loop {
        if tgk {
            work[1_i32] = (d[1_i32] - tmp);
            dmax2 = (work[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    work[(n + i)] = (l[i] / work[i]);
                    work[(i + 1)] = ((d[(i + 1)] - tmp) - (work[(n + i)] * l[i]));
                    dmax2 = fmax(dmax2, (work[(i + 1)]).abs());

                    i += st_;
                }
            }
        } else {
            s = -(tmp);
            work[1_i32] = (d[1_i32] + s);
            dmax2 = (work[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    work[(n + i)] = (ld[i] / work[i]);
                    s = (((s * work[(n + i)]) * l[i]) - tmp);
                    work[(i + 1)] = (d[(i + 1)] + s);
                    dmax2 = fmax(dmax2, (work[(i + 1)]).abs());

                    i += st_;
                }
            }
        }
        'l50: {
            if ((dmax2 * zero) != zero) {
                ntry = (ntry + 1);
                if (ntry > 10) {
                    break 'l50;
                }
                tmp = (tmp + (((tmp).abs() + one) * delta));
                delta = (lit(2.0) * delta);
                continue 'l30;
            }
            if (dmax2 < dmax1) {
                sigma = tmp;
                {
                    scopy(n, work, 1, dplus, 1);
                }
                {
                    let w2_ = vwin(
                        work,
                        ((n + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((n + 1) - 1),
                            i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1))),
                        ),
                    );
                    scopy((n - 1), &w2_, 1, lplus, 1);
                }
            }
        }
        break 'l30;
    }

    degen = false;
    if false {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, (ilast - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((w[(i + 1)] - w[i]) < ((lit(100.0) * eps) * (w[i]).abs())) {
                    degen = true;
                }

                i += st_;
            }
        }
    }
    if degen {
        pert = (lit(4.0) * eps);
        {
            larnv_seed(slarnv, 2, &mut iseed, n, work);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                dplus[i] = (dplus[i] * (one + (work[i] * pert)));

                i += st_;
            }
        }
        {
            larnv_seed(slarnv, 2, &mut iseed, (n - 1), work);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                lplus[i] = (lplus[i] * (one + (work[i] * pert)));

                i += st_;
            }
        }
    }
    {
        *sigma_out = sigma;
        return Ok(info);
    }

    *sigma_out = sigma;
    Ok(info)
}

/// Real Double Precision implementation of `dlarrf_tgk`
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
pub fn dlarrf_tgk(
    rep: char,
    n: i32,
    d: &Fa<f64>,
    l: &Fa<f64>,
    ld: &Fa<f64>,
    lld: &Fa<f64>,
    ifirst: i32,
    ilast: i32,
    w: &Fa<f64>,
    sigma_out: &mut f64,
    mut dplus: &mut Fa<f64>,
    mut lplus: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iseed: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut sigma = *sigma_out;
    let mut info: i32 = 0;
    let mut tgk: bool = false;
    let mut degen: bool = false;
    let mut i: i32 = 0;
    let mut ntry: i32 = 0;
    let mut delta: f64 = zero;
    let mut dmax1: f64 = zero;
    let mut dmax2: f64 = zero;
    let mut eps: f64 = zero;
    let mut s: f64 = zero;
    let mut tmp: f64 = zero;
    let mut pert: f64 = zero;
    info = 0;
    if !(lsame(rep, 'L') || lsame(rep, 'T')) {
        info = -(1);
        {
            *sigma_out = sigma;
            return Ok(info);
        }
    }
    tgk = lsame(rep, 'T');
    eps = dlamch(MachineParam::Precision);
    sigma = w[ifirst];
    delta = (lit(2.0) * eps);
    ntry = 0;
    'l10: loop {
        if tgk {
            dplus[1_i32] = (d[1_i32] - sigma);
            dmax1 = (dplus[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    lplus[i] = (l[i] / dplus[i]);
                    dplus[(i + 1)] = ((d[(i + 1)] - sigma) - (lplus[i] * l[i]));
                    dmax1 = fmax(dmax1, (dplus[(i + 1)]).abs());

                    i += st_;
                }
            }
        } else {
            s = -(sigma);
            dplus[1_i32] = (d[1_i32] + s);
            dmax1 = (dplus[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    lplus[i] = (ld[i] / dplus[i]);
                    s = (((s * lplus[i]) * l[i]) - sigma);
                    dplus[(i + 1)] = (d[(i + 1)] + s);
                    dmax1 = fmax(dmax1, (dplus[(i + 1)]).abs());

                    i += st_;
                }
            }
        }
        if ((dmax1 * zero) != zero) {
            ntry = (ntry + 1);
            if (ntry > 10) {
                info = 1;
                {
                    *sigma_out = sigma;
                    return Ok(info);
                }
            }
            sigma = (sigma - (((sigma).abs() + one) * delta));
            delta = (lit(2.0) * delta);
            continue 'l10;
        }
        break 'l10;
    }
    tmp = w[ilast];
    delta = (lit(2.0) * eps);
    ntry = 0;
    'l30: loop {
        if tgk {
            work[1_i32] = (d[1_i32] - tmp);
            dmax2 = (work[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    work[(n + i)] = (l[i] / work[i]);
                    work[(i + 1)] = ((d[(i + 1)] - tmp) - (work[(n + i)] * l[i]));
                    dmax2 = fmax(dmax2, (work[(i + 1)]).abs());

                    i += st_;
                }
            }
        } else {
            s = -(tmp);
            work[1_i32] = (d[1_i32] + s);
            dmax2 = (work[1_i32]).abs();
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    work[(n + i)] = (ld[i] / work[i]);
                    s = (((s * work[(n + i)]) * l[i]) - tmp);
                    work[(i + 1)] = (d[(i + 1)] + s);
                    dmax2 = fmax(dmax2, (work[(i + 1)]).abs());

                    i += st_;
                }
            }
        }
        'l50: {
            if ((dmax2 * zero) != zero) {
                ntry = (ntry + 1);
                if (ntry > 10) {
                    break 'l50;
                }
                tmp = (tmp + (((tmp).abs() + one) * delta));
                delta = (lit(2.0) * delta);
                continue 'l30;
            }
            if (dmax2 < dmax1) {
                sigma = tmp;
                {
                    dcopy(n, work, 1, dplus, 1);
                }
                {
                    let w2_ = vwin(
                        work,
                        ((n + 1) - 1),
                        i32::min(
                            work.len() as i32 - ((n + 1) - 1),
                            i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1))),
                        ),
                    );
                    dcopy((n - 1), &w2_, 1, lplus, 1);
                }
            }
        }
        break 'l30;
    }

    degen = false;
    if false {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ifirst, (ilast - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((w[(i + 1)] - w[i]) < ((lit(100.0) * eps) * (w[i]).abs())) {
                    degen = true;
                }

                i += st_;
            }
        }
    }
    if degen {
        pert = (lit(4.0) * eps);
        {
            larnv_seed(dlarnv, 2, &mut iseed, n, work);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                dplus[i] = (dplus[i] * (one + (work[i] * pert)));

                i += st_;
            }
        }
        {
            larnv_seed(dlarnv, 2, &mut iseed, (n - 1), work);
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                lplus[i] = (lplus[i] * (one + (work[i] * pert)));

                i += st_;
            }
        }
    }
    {
        *sigma_out = sigma;
        return Ok(info);
    }

    *sigma_out = sigma;
    Ok(info)
}

/// Real Single Precision implementation of `slarrv_tgk`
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
pub fn slarrv_tgk(
    n: i32,
    mut d: &mut Fa<f32>,
    mut l: &mut Fa<f32>,
    isplit: &Fa<i32>,
    m: i32,
    w: &Fa<f32>,
    iblock: &Fa<i32>,
    indexw: &Fa<i32>,
    gersch: &Fa<f32>,
    tol: f32,
    mut z: &mut Fa<f32>,
    ldz: i32,
    mut isuppz: &mut Fa<i32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    let cap_: i32 = 6 * (n).max(0) + 64;
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rep: char = ' ';
    let mut done1: bool = false;
    let mut done2: bool = false;
    let mut nomgs: bool = false;
    let mut ktot2ok: bool = false;
    let mut i: i32 = 0;
    let mut ibegin: i32 = 0;
    let mut iend: i32 = 0;
    let mut iindc1: i32 = 0;
    let mut iindc2: i32 = 0;
    let mut iindr: i32 = 0;
    let mut iindwk: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut im: i32 = 0;
    let mut in_: i32 = 0;
    let mut inderr: i32 = 0;
    let mut indgap: i32 = 0;
    let mut indld: i32 = 0;
    let mut indlld: i32 = 0;
    let mut indwrk: i32 = 0;
    let mut iter: i32 = 0;
    let mut iter2: i32 = 0;
    let mut itmp1: i32 = 0;
    let mut itmp2: i32 = 0;
    let mut j: i32 = 0;
    let mut jblk: i32 = 0;
    let mut k: i32 = 0;
    let mut k2: i32 = 0;
    let mut ktot: i32 = 0;
    let mut ktot2: i32 = 0;
    let mut nclus: i32 = 0;
    let mut ndepth: i32 = 0;
    let mut ndone: i32 = 0;
    let mut newcls: i32 = 0;
    let mut newfrs: i32 = 0;
    let mut newftt: i32 = 0;
    let mut newlst: i32 = 0;
    let mut newsiz: i32 = 0;
    let mut oldcls: i32 = 0;
    let mut oldfst: i32 = 0;
    let mut oldien: i32 = 0;
    let mut oldlst: i32 = 0;
    let mut oldncl: i32 = 0;
    let mut p: i32 = 0;
    let mut parity: i32 = 0;
    let mut q: i32 = 0;
    let mut wbegin: i32 = 0;
    let mut wend: i32 = 0;
    let mut zfrom: i32 = 0;
    let mut zto: i32 = 0;
    let mut eps: f32 = zero;
    let mut gap: f32 = zero;
    let mut gap2: f32 = zero;
    let mut lambda: f32 = zero;
    let mut lambda2: f32 = zero;
    let mut mgstol: f32 = zero;
    let mut mingma: f32 = zero;
    let mut mingma2: f32 = zero;
    let mut minrgp: f32 = zero;
    let mut nrminv: f32 = zero;
    let mut nrminv2: f32 = zero;
    let mut relgap: f32 = zero;
    let mut reltol: f32 = zero;
    let mut resid: f32 = zero;
    let mut resid2: f32 = zero;
    let mut rqcorr: f32 = zero;
    let mut rqcorr2: f32 = zero;
    let mut sigma: f32 = zero;
    let mut tmp: f32 = zero;
    let mut tmp2: f32 = zero;
    let mut ztz: f32 = zero;
    let mut ztz2: f32 = zero;
    let mut temp_s: Fa<i32> = FortranArray::new(&vec![0; (1) as usize], &[(1) as usize]);
    let temp = &mut temp_s;
    let mut iseed_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let iseed = &mut iseed_s;
    iseed[1_i32] = 1;
    iseed[2_i32] = 13;
    iseed[3_i32] = 257;
    iseed[4_i32] = 2047;
    inderr = n;
    indld = (2 * n);
    indlld = (3 * n);
    indgap = (4 * n);
    indwrk = ((5 * n) + 1);
    iindr = n;
    iindc1 = (2 * n);
    iindc2 = (3 * n);
    iindwk = ((4 * n) + 1);
    eps = slamch(MachineParam::Precision);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        slaset(None, n, m, zero, zero, z, ldz);
    }
    mgstol = (lit(100.0) * eps);
    ibegin = 1;
    wbegin = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, iblock[m], 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            iend = isplit[jblk];
            wend = (wbegin - 1);
            'l171: loop {
                if (wend < m) {
                    if (iblock[(wend + 1)] == jblk) {
                        wend = (wend + 1);
                        continue 'l171;
                    }
                }
                break 'l171;
            }
            'l170: {
                if (wend < wbegin) {
                    ibegin = (iend + 1);
                    break 'l170;
                }
                if (ibegin == iend) {
                    z[(ibegin, wbegin)] = one;
                    isuppz[((2 * wbegin) - 1)] = ibegin;
                    isuppz[(2 * wbegin)] = ibegin;
                    ibegin = (iend + 1);
                    wbegin = (wend + 1);
                    break 'l170;
                }
                oldien = (ibegin - 1);
                in_ = (iend - oldien);
                reltol = fmin(lit(0.003), (one / fr(in_)));
                im = ((wend - wbegin) + 1);
                {
                    let w2_ = vwin(
                        w,
                        (wbegin - 1),
                        i32::min(
                            i32::min(w.len() as i32 - (wbegin - 1), cap_),
                            i32::max(1, 1 + ((im) - 1) * i32::abs((1))),
                        ),
                    );
                    scopy(im, &w2_, 1, work, 1);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (im - 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[(inderr + i)] = (eps * (work[i]).abs());
                        work[(indgap + i)] = (work[(i + 1)] - work[i]);

                        i += st_;
                    }
                }
                work[(inderr + im)] = (eps * (work[im]).abs());
                work[(indgap + im)] = fmax((work[im]).abs(), eps);
                ndone = 0;
                ndepth = 0;
                parity = 1;
                nclus = 1;
                iwork[(iindc1 + 1)] = 1;
                iwork[(iindc1 + 2)] = im;
                'l40: loop {
                    if ((ndone < im) && (ndepth <= (4 * n))) {
                        if (ndepth == 0) {
                            rep = 'T';
                        } else {
                            rep = 'L';
                        }
                        oldncl = nclus;
                        nclus = 0;
                        parity = (1 - parity);
                        if (parity == 0) {
                            oldcls = iindc1;
                            newcls = iindc2;
                        } else {
                            oldcls = iindc2;
                            newcls = iindc1;
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, oldncl, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                j = (oldcls + (2 * i));
                                oldfst = iwork[(j - 1)];
                                oldlst = iwork[j];
                                if (ndepth > 0) {
                                    j = ((wbegin + oldfst) - 1);
                                    {
                                        let w2_ = vwin(
                                            z,
                                            (ibegin - 1 + (j - 1) * (z.get_shape()[0] as i32)),
                                            i32::min(
                                                i32::min(
                                                    z.len() as i32
                                                        - (ibegin - 1
                                                            + (j - 1) * (z.get_shape()[0] as i32)),
                                                    cap_,
                                                ),
                                                i32::max(1, 1 + ((in_) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_n = (1 + (((in_) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            d,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        scopy(in_, &w2_, 1, &mut w4_, 1);
                                        vput_(
                                            d,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_ = vwin(
                                            z,
                                            (ibegin - 1
                                                + ((j + 1) - 1) * (z.get_shape()[0] as i32)),
                                            i32::min(
                                                i32::min(
                                                    z.len() as i32
                                                        - (ibegin - 1
                                                            + ((j + 1) - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                    cap_,
                                                ),
                                                i32::max(1, 1 + ((in_ - 1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_n = (1 + (((in_ - 1) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            l,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_ - 1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        scopy((in_ - 1), &w2_, 1, &mut w4_, 1);
                                        vput_(
                                            l,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_ - 1) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let (w2_ld, w2_c) = (
                                            (ldz).max(1),
                                            (((i32::min(
                                                z.len() as i32
                                                    - (ibegin - 1
                                                        + (j - 1) * (z.get_shape()[0] as i32)),
                                                cap_,
                                            ))
                                            .max(1)
                                                + (ldz).max(1)
                                                - 1)
                                                / (ldz).max(1))
                                            .max(1),
                                        );
                                        let mut w2_ = mwin(
                                            z,
                                            (ibegin - 1 + (j - 1) * (z.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(w2_c, i32::max(1, (2))),
                                        );
                                        let w2_o = w2_.clone();
                                        slaset(None, in_, 2, zero, zero, &mut w2_, ldz);
                                        mput_(
                                            z,
                                            (ibegin - 1 + (j - 1) * (z.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(w2_c, i32::max(1, (2))),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                k = ibegin;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (in_ - 1), 1);
                                    j = lo_;
                                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                        tmp = (d[k] * l[k]);
                                        work[(indld + j)] = tmp;
                                        work[(indlld + j)] = (tmp * l[k]);
                                        k = (k + 1);

                                        j += st_;
                                    }
                                }
                                if (ndepth > 0) {
                                    p = indexw[((wbegin - 1) + oldfst)];
                                    q = indexw[((wbegin - 1) + oldlst)];
                                    {
                                        let w2_ = vwin(
                                            d,
                                            (ibegin - 1),
                                            i32::min(d.len() as i32 - (ibegin - 1), cap_),
                                        );
                                        let w4_ = vwin(
                                            l,
                                            (ibegin - 1),
                                            i32::min(l.len() as i32 - (ibegin - 1), cap_),
                                        );
                                        let w6_ = vwin(
                                            work,
                                            ((indld + 1) - 1),
                                            i32::min(work.len() as i32 - ((indld + 1) - 1), cap_),
                                        );
                                        let w8_ = vwin(
                                            work,
                                            ((indlld + 1) - 1),
                                            i32::min(work.len() as i32 - ((indlld + 1) - 1), cap_),
                                        );
                                        let w10_n = (i32::min(
                                            work.len() as i32 - ((indgap + 1) - 1),
                                            cap_,
                                        ))
                                        .max(1);
                                        let mut w10_ = vwin(work, ((indgap + 1) - 1), w10_n);
                                        let w10_o = w10_.clone();
                                        let w12_n = (i32::min(
                                            work.len() as i32 - ((inderr + 1) - 1),
                                            cap_,
                                        ))
                                        .max(1);
                                        let mut w12_ = vwin(work, ((inderr + 1) - 1), w12_n);
                                        let w12_o = w12_.clone();
                                        let w14_n = (i32::min(
                                            work.len() as i32 - ((indwrk + in_) - 1),
                                            cap_,
                                        ))
                                        .max(1);
                                        let mut w14_ = vwin(work, ((indwrk + in_) - 1), w14_n);
                                        let w14_o = w14_.clone();
                                        let w16_n =
                                            (i32::min(iwork.len() as i32 - (iindwk - 1), cap_))
                                                .max(1);
                                        let mut w16_ = vwin(iwork, (iindwk - 1), w16_n);
                                        let w16_o = w16_.clone();
                                        let t_ = slarrb_tgk(
                                            in_,
                                            &w2_,
                                            &w4_,
                                            &w6_,
                                            &w8_,
                                            p,
                                            q,
                                            reltol,
                                            (lit(4.0) * eps),
                                            (p - oldfst),
                                            work,
                                            &mut w10_,
                                            &mut w12_,
                                            &mut w14_,
                                            &mut w16_,
                                        )?;
                                        iinfo = t_;
                                        vput_(work, ((indgap + 1) - 1), w10_n, &w10_, &w10_o);
                                        vput_(work, ((inderr + 1) - 1), w12_n, &w12_, &w12_o);
                                        vput_(work, ((indwrk + in_) - 1), w14_n, &w14_, &w14_o);
                                        vput_(iwork, (iindwk - 1), w16_n, &w16_, &w16_o);
                                    }
                                    if (iinfo != 0) {
                                        info = 3;
                                        {
                                            return Ok(info);
                                        }
                                    }
                                }
                                newfrs = oldfst;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (oldfst, oldlst, 1);
                                    j = lo_;
                                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                        'l140: {
                                            if ((j == oldlst)
                                                || (work[(indgap + j)]
                                                    >= (reltol * (work[j]).abs())))
                                            {
                                                newlst = j;
                                            } else {
                                                relgap = (work[(indgap + j)] / (work[j]).abs());
                                                if (j == newfrs) {
                                                    minrgp = relgap;
                                                } else {
                                                    minrgp = fmin(minrgp, relgap);
                                                }
                                                break 'l140;
                                            }
                                            newsiz = ((newlst - newfrs) + 1);
                                            newftt = ((wbegin + newfrs) - 1);
                                            nomgs = (((newsiz == 1) || (newsiz > 1))
                                                || (minrgp < mgstol));
                                            if ((newsiz > 1) && nomgs) {
                                                {
                                                    let w2_ = vwin(
                                                        d,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            d.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w4_ = vwin(
                                                        l,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            l.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w6_ = vwin(
                                                        work,
                                                        ((indld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w8_ = vwin(
                                                        work,
                                                        ((indlld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indlld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w10_n = (i32::min(
                                                        z.len() as i32
                                                            - (ibegin - 1
                                                                + (newftt - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w10_ = vwin(
                                                        z,
                                                        (ibegin - 1
                                                            + (newftt - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w10_n,
                                                    );
                                                    let w10_o = w10_.clone();
                                                    let w12_n = (i32::min(
                                                        z.len() as i32
                                                            - (ibegin - 1
                                                                + ((newftt + 1) - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w12_ = vwin(
                                                        z,
                                                        (ibegin - 1
                                                            + ((newftt + 1) - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                    );
                                                    let w12_o = w12_.clone();
                                                    let w14_n = (i32::min(
                                                        work.len() as i32 - (indwrk - 1),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w14_ = vwin(work, (indwrk - 1), w14_n);
                                                    let w14_o = w14_.clone();
                                                    let t_ = slarrf_tgk(
                                                        rep, in_, &w2_, &w4_, &w6_, &w8_, newfrs,
                                                        newlst, work, &mut sigma, &mut w10_,
                                                        &mut w12_, &mut w14_, iseed,
                                                    )?;
                                                    info = t_;
                                                    vput_(
                                                        z,
                                                        (ibegin - 1
                                                            + (newftt - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w10_n,
                                                        &w10_,
                                                        &w10_o,
                                                    );
                                                    vput_(
                                                        z,
                                                        (ibegin - 1
                                                            + ((newftt + 1) - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                        &w12_,
                                                        &w12_o,
                                                    );
                                                    vput_(work, (indwrk - 1), w14_n, &w14_, &w14_o);
                                                }
                                                if (info == 0) {
                                                    tmp = (eps * ((sigma).abs()));
                                                    {
                                                        let (lo_, hi_, st_): (i32, i32, i32) =
                                                            (newfrs, newlst, 1);
                                                        k = lo_;
                                                        while (st_ > 0 && k <= hi_)
                                                            || (st_ < 0 && k >= hi_)
                                                        {
                                                            work[k] = (work[k] - sigma);
                                                            work[(indgap + k)] =
                                                                fmax(work[(indgap + k)], tmp);
                                                            work[(inderr + k)] =
                                                                (work[(inderr + k)] + tmp);

                                                            k += st_;
                                                        }
                                                    }
                                                    nclus = (nclus + 1);
                                                    k = (newcls + (2 * nclus));
                                                    iwork[(k - 1)] = newfrs;
                                                    iwork[k] = newlst;
                                                } else {
                                                    info = 0;
                                                    if (minrgp >= mgstol) {
                                                        info = 3;
                                                        {
                                                            return Ok(info);
                                                        }
                                                    } else if (rep == 'T') {
                                                        info = 2;
                                                        {
                                                            return Ok(info);
                                                        }
                                                    } else {
                                                        work[indwrk] = d[ibegin];
                                                        {
                                                            let (lo_, hi_, st_): (i32, i32, i32) =
                                                                (1, (in_ - 1), 1);
                                                            k = lo_;
                                                            while (st_ > 0 && k <= hi_)
                                                                || (st_ < 0 && k >= hi_)
                                                            {
                                                                work[(indwrk + k)] = (d
                                                                    [(ibegin + k)]
                                                                    + work[(indlld + k)]);

                                                                k += st_;
                                                            }
                                                        }
                                                        {
                                                            let (lo_, hi_, st_): (i32, i32, i32) =
                                                                (1, newsiz, 1);
                                                            k = lo_;
                                                            while (st_ > 0 && k <= hi_)
                                                                || (st_ < 0 && k >= hi_)
                                                            {
                                                                iwork[((iindwk + k) - 1)] = 1;

                                                                k += st_;
                                                            }
                                                        }
                                                        {
                                                            let (lo_, hi_, st_): (i32, i32, i32) =
                                                                (newfrs, newlst, 1);
                                                            k = lo_;
                                                            while (st_ > 0 && k <= hi_)
                                                                || (st_ < 0 && k >= hi_)
                                                            {
                                                                isuppz[((2 * (oldien + k)) - 1)] =
                                                                    1;
                                                                isuppz[(2 * (oldien + k))] = in_;

                                                                k += st_;
                                                            }
                                                        }
                                                        temp[1_i32] = in_;
                                                        {
                                                            let w2_ = vwin(
                                                                work,
                                                                (indwrk - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - (indwrk - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let w4_ = vwin(
                                                                work,
                                                                ((indld + 1) - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - ((indld + 1) - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_) - 1),
                                                                ),
                                                            );
                                                            let w6_ = vwin(
                                                                work,
                                                                (newfrs - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - (newfrs - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let w8_ = vwin(
                                                                iwork,
                                                                (iindwk - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        iwork.len() as i32
                                                                            - (iindwk - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let w10_ = vwin(
                                                                temp,
                                                                (1 - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        temp.len() as i32 - (1 - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let (w12_ld, w12_c) = (
                                                                (ldz).max(1),
                                                                (((i32::min(
                                                                    z.len() as i32
                                                                        - (ibegin - 1
                                                                            + (newftt - 1)
                                                                                * (z.get_shape()[0]
                                                                                    as i32)),
                                                                    cap_,
                                                                ))
                                                                .max(1)
                                                                    + (ldz).max(1)
                                                                    - 1)
                                                                    / (ldz).max(1))
                                                                .max(1),
                                                            );
                                                            let mut w12_ = mwin(
                                                                z,
                                                                (ibegin - 1
                                                                    + (newftt - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                w12_ld,
                                                                i32::min(
                                                                    w12_c,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                            );
                                                            let w12_o = w12_.clone();
                                                            let w14_n = (i32::min(
                                                                work.len() as i32
                                                                    - ((indwrk + in_) - 1),
                                                                cap_,
                                                            ))
                                                            .max(1);
                                                            let mut w14_ = vwin(
                                                                work,
                                                                ((indwrk + in_) - 1),
                                                                i32::min(
                                                                    w14_n,
                                                                    i32::max(1, 5 * (in_)),
                                                                ),
                                                            );
                                                            let w14_o = w14_.clone();
                                                            let w16_n = (i32::min(
                                                                iwork.len() as i32
                                                                    - ((iindwk + in_) - 1),
                                                                cap_,
                                                            ))
                                                            .max(1);
                                                            let mut w16_ = vwin(
                                                                iwork,
                                                                ((iindwk + in_) - 1),
                                                                i32::min(w16_n, i32::max(1, (in_))),
                                                            );
                                                            let w16_o = w16_.clone();
                                                            let w18_n = (newsiz).max(1);
                                                            let mut w18_ = vwin(
                                                                iwork,
                                                                ((iindwk + (2 * in_)) - 1),
                                                                i32::min(
                                                                    w18_n,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                            );
                                                            let w18_o = w18_.clone();
                                                            let r_ = sstein(
                                                                in_, &w2_, &w4_, newsiz, &w6_,
                                                                &w8_, &w10_, &mut w12_, ldz,
                                                                &mut w14_, &mut w16_, &mut w18_,
                                                            )?;
                                                            iinfo = r_;
                                                            mput_(
                                                                z,
                                                                (ibegin - 1
                                                                    + (newftt - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                w12_ld,
                                                                i32::min(
                                                                    w12_c,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                                &w12_,
                                                                &w12_o,
                                                            );
                                                            vput_(
                                                                work,
                                                                ((indwrk + in_) - 1),
                                                                i32::min(
                                                                    w14_n,
                                                                    i32::max(1, 5 * (in_)),
                                                                ),
                                                                &w14_,
                                                                &w14_o,
                                                            );
                                                            vput_(
                                                                iwork,
                                                                ((iindwk + in_) - 1),
                                                                i32::min(w16_n, i32::max(1, (in_))),
                                                                &w16_,
                                                                &w16_o,
                                                            );
                                                            vput_(
                                                                iwork,
                                                                ((iindwk + (2 * in_)) - 1),
                                                                i32::min(
                                                                    w18_n,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                                &w18_,
                                                                &w18_o,
                                                            );
                                                        }
                                                        if (iinfo != 0) {
                                                            info = 2;
                                                            {
                                                                return Ok(info);
                                                            }
                                                        }
                                                        ndone = (ndone + newsiz);
                                                    }
                                                }
                                            } else if (newsiz > 1) {
                                                ktot = newftt;
                                                {
                                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                                        (newfrs, newlst, 1);
                                                    k = lo_;
                                                    while (st_ > 0 && k <= hi_)
                                                        || (st_ < 0 && k >= hi_)
                                                    {
                                                        iter = 0;
                                                        'l90: loop {
                                                            lambda = work[k];
                                                            {
                                                                let w2_ = vwin(
                                                                    d,
                                                                    (ibegin - 1),
                                                                    i32::min(
                                                                        d.len() as i32
                                                                            - (ibegin - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w4_ = vwin(
                                                                    l,
                                                                    (ibegin - 1),
                                                                    i32::min(
                                                                        l.len() as i32
                                                                            - (ibegin - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w6_ = vwin(
                                                                    work,
                                                                    ((indld + 1) - 1),
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - ((indld + 1) - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w8_ = vwin(
                                                                    work,
                                                                    ((indlld + 1) - 1),
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - ((indlld + 1) - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w10_ = vwin(
                                                                    gersch,
                                                                    (((2 * oldien) + 1) - 1),
                                                                    i32::min(
                                                                        gersch.len() as i32
                                                                            - (((2 * oldien) + 1)
                                                                                - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w12_n = (i32::min(
                                                                    z.len() as i32
                                                                        - (ibegin - 1
                                                                            + (ktot - 1)
                                                                                * (z.get_shape()[0]
                                                                                    as i32)),
                                                                    cap_,
                                                                ))
                                                                .max(1);
                                                                let mut w12_ = vwin(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (ktot - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    w12_n,
                                                                );
                                                                let w12_o = w12_.clone();
                                                                let mut t13_ =
                                                                    iwork[(iindr + ktot)];
                                                                let w15_n = (i32::min(
                                                                    isuppz.len() as i32
                                                                        - (((2 * ktot) - 1) - 1),
                                                                    cap_,
                                                                ))
                                                                .max(1);
                                                                let mut w15_ = vwin(
                                                                    isuppz,
                                                                    (((2 * ktot) - 1) - 1),
                                                                    w15_n,
                                                                );
                                                                let w15_o = w15_.clone();
                                                                let w17_n = (i32::min(
                                                                    work.len() as i32
                                                                        - (indwrk - 1),
                                                                    cap_,
                                                                ))
                                                                .max(1);
                                                                let mut w17_ =
                                                                    vwin(work, (indwrk - 1), w17_n);
                                                                let w17_o = w17_.clone();
                                                                slar1v_tgk(
                                                                    rep,
                                                                    in_,
                                                                    1,
                                                                    in_,
                                                                    lambda,
                                                                    &w2_,
                                                                    &w4_,
                                                                    &w6_,
                                                                    &w8_,
                                                                    w[((wbegin + k) - 1)],
                                                                    &w10_,
                                                                    &mut w12_,
                                                                    &mut ztz,
                                                                    &mut mingma,
                                                                    &mut t13_,
                                                                    &mut w15_,
                                                                    &mut w17_,
                                                                )?;
                                                                vput_(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (ktot - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    w12_n,
                                                                    &w12_,
                                                                    &w12_o,
                                                                );
                                                                iwork[(iindr + ktot)] = t13_;
                                                                vput_(
                                                                    isuppz,
                                                                    (((2 * ktot) - 1) - 1),
                                                                    w15_n,
                                                                    &w15_,
                                                                    &w15_o,
                                                                );
                                                                vput_(
                                                                    work,
                                                                    (indwrk - 1),
                                                                    w17_n,
                                                                    &w17_,
                                                                    &w17_o,
                                                                );
                                                            }
                                                            tmp = (one / ztz);
                                                            nrminv = (tmp).sqrt();
                                                            resid = ((mingma).abs() * nrminv);
                                                            rqcorr = (mingma * tmp);
                                                            if (k == in_) {
                                                                gap = work[((indgap + k) - 1)];
                                                            } else if (k == 1) {
                                                                gap = work[(indgap + k)];
                                                            } else {
                                                                gap = fmin(
                                                                    work[((indgap + k) - 1)],
                                                                    work[(indgap + k)],
                                                                );
                                                            }
                                                            iter = (iter + 1);
                                                            if ((resid > (tol * gap))
                                                                && ((rqcorr).abs()
                                                                    > ((lit(4.0) * eps)
                                                                        * (lambda).abs())))
                                                            {
                                                                work[k] = (lambda + rqcorr);
                                                                if (iter < 8) {
                                                                    continue 'l90;
                                                                }
                                                            }
                                                            break 'l90;
                                                        }
                                                        iwork[ktot] = 1;
                                                        if (newsiz == 1) {
                                                            ndone = (ndone + 1);
                                                        }
                                                        zfrom = isuppz[((2 * ktot) - 1)];
                                                        zto = isuppz[(2 * ktot)];
                                                        {
                                                            let w2_n = (1
                                                                + ((((zto - zfrom) + 1) - 1)
                                                                    * i32::abs((1))))
                                                            .max(1);
                                                            let mut w2_ = vwin(
                                                                z,
                                                                (((ibegin + zfrom) - 1) - 1
                                                                    + (ktot - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                i32::min(
                                                                    w2_n,
                                                                    i32::max(
                                                                        1,
                                                                        1 + (((zto - zfrom) + 1)
                                                                            - 1)
                                                                            * i32::abs((1)),
                                                                    ),
                                                                ),
                                                            );
                                                            let w2_o = w2_.clone();
                                                            sscal(
                                                                ((zto - zfrom) + 1),
                                                                nrminv,
                                                                &mut w2_,
                                                                1,
                                                            );
                                                            vput_(
                                                                z,
                                                                (((ibegin + zfrom) - 1) - 1
                                                                    + (ktot - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                i32::min(
                                                                    w2_n,
                                                                    i32::max(
                                                                        1,
                                                                        1 + (((zto - zfrom) + 1)
                                                                            - 1)
                                                                            * i32::abs((1)),
                                                                    ),
                                                                ),
                                                                &w2_,
                                                                &w2_o,
                                                            );
                                                        }
                                                        ktot = (ktot + 1);

                                                        k += st_;
                                                    }
                                                }
                                                if (newsiz > 1) {
                                                    itmp1 = isuppz[((2 * newftt) - 1)];
                                                    itmp2 = isuppz[(2 * newftt)];
                                                    ktot = (oldien + newlst);
                                                    {
                                                        let (lo_, hi_, st_): (i32, i32, i32) =
                                                            ((newftt + 1), ktot, 1);
                                                        p = lo_;
                                                        while (st_ > 0 && p <= hi_)
                                                            || (st_ < 0 && p >= hi_)
                                                        {
                                                            {
                                                                let (lo_, hi_, st_): (
                                                                    i32,
                                                                    i32,
                                                                    i32,
                                                                ) = (newftt, (p - 1), 1);
                                                                q = lo_;
                                                                while (st_ > 0 && q <= hi_)
                                                                    || (st_ < 0 && q >= hi_)
                                                                {
                                                                    tmp = -({
                                                                        let w2_ = vwin(z, (ibegin - 1 + (p - 1) * (z.get_shape()[0] as i32)), i32::min(i32::min(z.len() as i32 - (ibegin - 1 + (p - 1) * (z.get_shape()[0] as i32)), cap_), i32::max(1, 1+((in_)-1)*i32::abs((1)))));
                                                                        let w4_ = vwin(z, (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), i32::min(i32::min(z.len() as i32 - (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), cap_), i32::max(1, 1+((in_)-1)*i32::abs((1)))));
                                                                        let r_ = sdot(
                                                                            in_, &w2_, 1, &w4_, 1,
                                                                        );
                                                                        r_
                                                                    });
                                                                    {
                                                                        let w2_ = vwin(z, (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), i32::min(i32::min(z.len() as i32 - (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), cap_), i32::max(1, 1+((in_)-1)*i32::abs((1)))));
                                                                        let w4_n = (1
                                                                            + (((in_) - 1)
                                                                                * i32::abs((1))))
                                                                        .max(1);
                                                                        let mut w4_ = vwin(
                                                                            z,
                                                                            (ibegin - 1
                                                                                + (p - 1)
                                                                                    * (z.get_shape()
                                                                                        [0]
                                                                                        as i32)),
                                                                            i32::min(
                                                                                w4_n,
                                                                                i32::max(
                                                                                    1,
                                                                                    1 + ((in_) - 1)
                                                                                        * i32::abs(
                                                                                            (1),
                                                                                        ),
                                                                                ),
                                                                            ),
                                                                        );
                                                                        let w4_o = w4_.clone();
                                                                        saxpy(
                                                                            in_, tmp, &w2_, 1,
                                                                            &mut w4_, 1,
                                                                        );
                                                                        vput_(
                                                                            z,
                                                                            (ibegin - 1
                                                                                + (p - 1)
                                                                                    * (z.get_shape()
                                                                                        [0]
                                                                                        as i32)),
                                                                            i32::min(
                                                                                w4_n,
                                                                                i32::max(
                                                                                    1,
                                                                                    1 + ((in_) - 1)
                                                                                        * i32::abs(
                                                                                            (1),
                                                                                        ),
                                                                                ),
                                                                            ),
                                                                            &w4_,
                                                                            &w4_o,
                                                                        );
                                                                    }

                                                                    q += st_;
                                                                }
                                                            }
                                                            tmp = (one
                                                                / {
                                                                    let w2_ = vwin(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (p - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    i32::min(
                                                                        i32::min(z.len() as i32
                                                                            - (ibegin - 1
                                                                                + (p - 1)
                                                                                    * (z.get_shape()
                                                                                        [0]
                                                                                        as i32)), cap_),
                                                                        i32::max(
                                                                            1,
                                                                            1 + ((in_) - 1)
                                                                                * i32::abs((1)),
                                                                        ),
                                                                    ),
                                                                );
                                                                    let r_ = snrm2(in_, &w2_, 1);
                                                                    r_
                                                                });
                                                            {
                                                                let w2_n = (1
                                                                    + (((in_) - 1)
                                                                        * i32::abs((1))))
                                                                .max(1);
                                                                let mut w2_ = vwin(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (p - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    i32::min(
                                                                        w2_n,
                                                                        i32::max(
                                                                            1,
                                                                            1 + ((in_) - 1)
                                                                                * i32::abs((1)),
                                                                        ),
                                                                    ),
                                                                );
                                                                let w2_o = w2_.clone();
                                                                sscal(in_, tmp, &mut w2_, 1);
                                                                vput_(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (p - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    i32::min(
                                                                        w2_n,
                                                                        i32::max(
                                                                            1,
                                                                            1 + ((in_) - 1)
                                                                                * i32::abs((1)),
                                                                        ),
                                                                    ),
                                                                    &w2_,
                                                                    &w2_o,
                                                                );
                                                            }
                                                            itmp1 =
                                                                imin(itmp1, isuppz[((2 * p) - 1)]);
                                                            itmp2 = imax(itmp2, isuppz[(2 * p)]);

                                                            p += st_;
                                                        }
                                                    }
                                                    {
                                                        let (lo_, hi_, st_): (i32, i32, i32) =
                                                            (newftt, ktot, 1);
                                                        p = lo_;
                                                        while (st_ > 0 && p <= hi_)
                                                            || (st_ < 0 && p >= hi_)
                                                        {
                                                            isuppz[((2 * p) - 1)] = itmp1;
                                                            isuppz[(2 * p)] = itmp2;

                                                            p += st_;
                                                        }
                                                    }
                                                    ndone = (ndone + newsiz);
                                                }
                                            } else {
                                                iwork[newftt] = -(1);
                                            }
                                            newfrs = (j + 1);
                                        }

                                        j += st_;
                                    }
                                }
                                k = oldfst;
                                'l141: loop {
                                    if (k <= oldlst) {
                                        ktot = ((wbegin + k) - 1);
                                        if (iwork[ktot] != -(1)) {
                                            k = (k + 1);
                                            continue 'l141;
                                        }
                                        k2 = (k + 1);
                                        if (k2 <= oldlst) {
                                            ktot2 = ((wbegin + k2) - 1);
                                        } else {
                                            ktot2 = 0;
                                        }
                                        ktot2ok = false;
                                        if (ktot2 > 0) {
                                            if (iwork[ktot2] == -(1)) {
                                                ktot2ok = true;
                                            }
                                        }
                                        if ktot2ok {
                                            iter = 0;
                                            iter2 = 0;
                                            done1 = false;
                                            done2 = false;
                                            'l142: loop {
                                                lambda = work[k];
                                                lambda2 = work[k2];
                                                if !(done1) {
                                                    {
                                                        let w2_ = vwin(
                                                            d,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                d.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w4_ = vwin(
                                                            l,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                l.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w6_ = vwin(
                                                            work,
                                                            ((indld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w8_ = vwin(
                                                            work,
                                                            ((indlld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indlld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w10_ = vwin(
                                                            gersch,
                                                            (((2 * oldien) + 1) - 1),
                                                            i32::min(
                                                                gersch.len() as i32
                                                                    - (((2 * oldien) + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w12_n = (i32::min(
                                                            z.len() as i32
                                                                - (ibegin - 1
                                                                    + (ktot - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w12_ = vwin(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                        );
                                                        let w12_o = w12_.clone();
                                                        let mut t13_ = iwork[(iindr + ktot)];
                                                        let w15_n = (i32::min(
                                                            isuppz.len() as i32
                                                                - (((2 * ktot) - 1) - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w15_ = vwin(
                                                            isuppz,
                                                            (((2 * ktot) - 1) - 1),
                                                            w15_n,
                                                        );
                                                        let w15_o = w15_.clone();
                                                        let w17_n = (i32::min(
                                                            work.len() as i32 - (indwrk - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w17_ =
                                                            vwin(work, (indwrk - 1), w17_n);
                                                        let w17_o = w17_.clone();
                                                        slar1v_tgk(
                                                            rep,
                                                            in_,
                                                            1,
                                                            in_,
                                                            lambda,
                                                            &w2_,
                                                            &w4_,
                                                            &w6_,
                                                            &w8_,
                                                            w[((wbegin + k) - 1)],
                                                            &w10_,
                                                            &mut w12_,
                                                            &mut ztz,
                                                            &mut mingma,
                                                            &mut t13_,
                                                            &mut w15_,
                                                            &mut w17_,
                                                        )?;
                                                        vput_(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                            &w12_,
                                                            &w12_o,
                                                        );
                                                        iwork[(iindr + ktot)] = t13_;
                                                        vput_(
                                                            isuppz,
                                                            (((2 * ktot) - 1) - 1),
                                                            w15_n,
                                                            &w15_,
                                                            &w15_o,
                                                        );
                                                        vput_(
                                                            work,
                                                            (indwrk - 1),
                                                            w17_n,
                                                            &w17_,
                                                            &w17_o,
                                                        );
                                                    }
                                                }
                                                if !(done2) {
                                                    {
                                                        let w2_ = vwin(
                                                            d,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                d.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w4_ = vwin(
                                                            l,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                l.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w6_ = vwin(
                                                            work,
                                                            ((indld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w8_ = vwin(
                                                            work,
                                                            ((indlld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indlld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w10_ = vwin(
                                                            gersch,
                                                            (((2 * oldien) + 1) - 1),
                                                            i32::min(
                                                                gersch.len() as i32
                                                                    - (((2 * oldien) + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w12_n = (i32::min(
                                                            z.len() as i32
                                                                - (ibegin - 1
                                                                    + (ktot2 - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w12_ = vwin(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot2 - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                        );
                                                        let w12_o = w12_.clone();
                                                        let mut t13_ = iwork[(iindr + ktot2)];
                                                        let w15_n = (i32::min(
                                                            isuppz.len() as i32
                                                                - (((2 * ktot2) - 1) - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w15_ = vwin(
                                                            isuppz,
                                                            (((2 * ktot2) - 1) - 1),
                                                            w15_n,
                                                        );
                                                        let w15_o = w15_.clone();
                                                        let w17_n = (i32::min(
                                                            work.len() as i32
                                                                - ((indwrk + (4 * in_)) - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w17_ = vwin(
                                                            work,
                                                            ((indwrk + (4 * in_)) - 1),
                                                            w17_n,
                                                        );
                                                        let w17_o = w17_.clone();
                                                        slar1v_tgk(
                                                            rep,
                                                            in_,
                                                            1,
                                                            in_,
                                                            lambda2,
                                                            &w2_,
                                                            &w4_,
                                                            &w6_,
                                                            &w8_,
                                                            w[((wbegin + k2) - 1)],
                                                            &w10_,
                                                            &mut w12_,
                                                            &mut ztz2,
                                                            &mut mingma2,
                                                            &mut t13_,
                                                            &mut w15_,
                                                            &mut w17_,
                                                        )?;
                                                        vput_(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot2 - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                            &w12_,
                                                            &w12_o,
                                                        );
                                                        iwork[(iindr + ktot2)] = t13_;
                                                        vput_(
                                                            isuppz,
                                                            (((2 * ktot2) - 1) - 1),
                                                            w15_n,
                                                            &w15_,
                                                            &w15_o,
                                                        );
                                                        vput_(
                                                            work,
                                                            ((indwrk + (4 * in_)) - 1),
                                                            w17_n,
                                                            &w17_,
                                                            &w17_o,
                                                        );
                                                    }
                                                }
                                                if !(done1) {
                                                    tmp = (one / ztz);
                                                    nrminv = (tmp).sqrt();
                                                    resid = ((mingma).abs() * nrminv);
                                                    rqcorr = (mingma * tmp);
                                                    if (k == in_) {
                                                        gap = work[((indgap + k) - 1)];
                                                    } else if (k == 1) {
                                                        gap = work[(indgap + k)];
                                                    } else {
                                                        gap = fmin(
                                                            work[((indgap + k) - 1)],
                                                            work[(indgap + k)],
                                                        );
                                                    }
                                                    iter = (iter + 1);
                                                    done1 = true;
                                                    if ((resid > (tol * gap))
                                                        && ((rqcorr).abs()
                                                            > ((lit(4.0) * eps) * (lambda).abs())))
                                                    {
                                                        work[k] = (lambda + rqcorr);
                                                        if (iter < 8) {
                                                            done1 = false;
                                                        }
                                                    }
                                                }
                                                if !(done2) {
                                                    tmp2 = (one / ztz2);
                                                    nrminv2 = (tmp2).sqrt();
                                                    resid2 = ((mingma2).abs() * nrminv2);
                                                    rqcorr2 = (mingma2 * tmp2);
                                                    if (k2 == in_) {
                                                        gap2 = work[((indgap + k2) - 1)];
                                                    } else if (k2 == 1) {
                                                        gap2 = work[(indgap + k2)];
                                                    } else {
                                                        gap2 = fmin(
                                                            work[((indgap + k2) - 1)],
                                                            work[(indgap + k2)],
                                                        );
                                                    }
                                                    iter2 = (iter2 + 1);
                                                    done2 = true;
                                                    if ((resid2 > (tol * gap2))
                                                        && ((rqcorr2).abs()
                                                            > ((lit(4.0) * eps) * (lambda2).abs())))
                                                    {
                                                        work[k2] = (lambda2 + rqcorr2);
                                                        if (iter2 < 8) {
                                                            done2 = false;
                                                        }
                                                    }
                                                }
                                                if (!(done1) || !(done2)) {
                                                    continue 'l142;
                                                }
                                                break 'l142;
                                            }
                                            iwork[ktot] = 1;
                                            ndone = (ndone + 1);
                                            zfrom = isuppz[((2 * ktot) - 1)];
                                            zto = isuppz[(2 * ktot)];
                                            {
                                                let w2_n = (1
                                                    + ((((zto - zfrom) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((zto - zfrom) + 1), nrminv, &mut w2_, 1);
                                                vput_(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            iwork[ktot2] = 1;
                                            ndone = (ndone + 1);
                                            zfrom = isuppz[((2 * ktot2) - 1)];
                                            zto = isuppz[(2 * ktot2)];
                                            {
                                                let w2_n = (1
                                                    + ((((zto - zfrom) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot2 - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((zto - zfrom) + 1), nrminv2, &mut w2_, 1);
                                                vput_(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot2 - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            k = (k + 2);
                                        } else {
                                            iter = 0;
                                            'l143: loop {
                                                lambda = work[k];
                                                {
                                                    let w2_ = vwin(
                                                        d,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            d.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w4_ = vwin(
                                                        l,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            l.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w6_ = vwin(
                                                        work,
                                                        ((indld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w8_ = vwin(
                                                        work,
                                                        ((indlld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indlld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w10_ = vwin(
                                                        gersch,
                                                        (((2 * oldien) + 1) - 1),
                                                        i32::min(
                                                            gersch.len() as i32
                                                                - (((2 * oldien) + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w12_n = (i32::min(
                                                        z.len() as i32
                                                            - (ibegin - 1
                                                                + (ktot - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w12_ = vwin(
                                                        z,
                                                        (ibegin - 1
                                                            + (ktot - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                    );
                                                    let w12_o = w12_.clone();
                                                    let mut t13_ = iwork[(iindr + ktot)];
                                                    let w15_n = (i32::min(
                                                        isuppz.len() as i32
                                                            - (((2 * ktot) - 1) - 1),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w15_ =
                                                        vwin(isuppz, (((2 * ktot) - 1) - 1), w15_n);
                                                    let w15_o = w15_.clone();
                                                    let w17_n = (i32::min(
                                                        work.len() as i32 - (indwrk - 1),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w17_ = vwin(work, (indwrk - 1), w17_n);
                                                    let w17_o = w17_.clone();
                                                    slar1v_tgk(
                                                        rep,
                                                        in_,
                                                        1,
                                                        in_,
                                                        lambda,
                                                        &w2_,
                                                        &w4_,
                                                        &w6_,
                                                        &w8_,
                                                        w[((wbegin + k) - 1)],
                                                        &w10_,
                                                        &mut w12_,
                                                        &mut ztz,
                                                        &mut mingma,
                                                        &mut t13_,
                                                        &mut w15_,
                                                        &mut w17_,
                                                    )?;
                                                    vput_(
                                                        z,
                                                        (ibegin - 1
                                                            + (ktot - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                        &w12_,
                                                        &w12_o,
                                                    );
                                                    iwork[(iindr + ktot)] = t13_;
                                                    vput_(
                                                        isuppz,
                                                        (((2 * ktot) - 1) - 1),
                                                        w15_n,
                                                        &w15_,
                                                        &w15_o,
                                                    );
                                                    vput_(work, (indwrk - 1), w17_n, &w17_, &w17_o);
                                                }
                                                tmp = (one / ztz);
                                                nrminv = (tmp).sqrt();
                                                resid = ((mingma).abs() * nrminv);
                                                rqcorr = (mingma * tmp);
                                                if (k == in_) {
                                                    gap = work[((indgap + k) - 1)];
                                                } else if (k == 1) {
                                                    gap = work[(indgap + k)];
                                                } else {
                                                    gap = fmin(
                                                        work[((indgap + k) - 1)],
                                                        work[(indgap + k)],
                                                    );
                                                }
                                                iter = (iter + 1);
                                                if ((resid > (tol * gap))
                                                    && ((rqcorr).abs()
                                                        > ((lit(4.0) * eps) * (lambda).abs())))
                                                {
                                                    work[k] = (lambda + rqcorr);
                                                    if (iter < 8) {
                                                        continue 'l143;
                                                    }
                                                }
                                                break 'l143;
                                            }
                                            iwork[ktot] = 1;
                                            ndone = (ndone + 1);
                                            zfrom = isuppz[((2 * ktot) - 1)];
                                            zto = isuppz[(2 * ktot)];
                                            {
                                                let w2_n = (1
                                                    + ((((zto - zfrom) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((zto - zfrom) + 1), nrminv, &mut w2_, 1);
                                                vput_(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            k = (k + 1);
                                        }
                                        continue 'l141;
                                    }
                                    break 'l141;
                                }

                                i += st_;
                            }
                        }
                        ndepth = (ndepth + 1);
                        continue 'l40;
                    }
                    break 'l40;
                }
                j = (2 * wbegin);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (wbegin, wend, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        isuppz[(j - 1)] = (isuppz[(j - 1)] + oldien);
                        isuppz[j] = (isuppz[j] + oldien);
                        j = (j + 2);

                        i += st_;
                    }
                }
                ibegin = (iend + 1);
                wbegin = (wend + 1);
            }

            jblk += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlarrv_tgk`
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
pub fn dlarrv_tgk(
    n: i32,
    mut d: &mut Fa<f64>,
    mut l: &mut Fa<f64>,
    isplit: &Fa<i32>,
    m: i32,
    w: &Fa<f64>,
    iblock: &Fa<i32>,
    indexw: &Fa<i32>,
    gersch: &Fa<f64>,
    tol: f64,
    mut z: &mut Fa<f64>,
    ldz: i32,
    mut isuppz: &mut Fa<i32>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    let cap_: i32 = 6 * (n).max(0) + 64;
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rep: char = ' ';
    let mut done1: bool = false;
    let mut done2: bool = false;
    let mut nomgs: bool = false;
    let mut ktot2ok: bool = false;
    let mut i: i32 = 0;
    let mut ibegin: i32 = 0;
    let mut iend: i32 = 0;
    let mut iindc1: i32 = 0;
    let mut iindc2: i32 = 0;
    let mut iindr: i32 = 0;
    let mut iindwk: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut im: i32 = 0;
    let mut in_: i32 = 0;
    let mut inderr: i32 = 0;
    let mut indgap: i32 = 0;
    let mut indld: i32 = 0;
    let mut indlld: i32 = 0;
    let mut indwrk: i32 = 0;
    let mut iter: i32 = 0;
    let mut iter2: i32 = 0;
    let mut itmp1: i32 = 0;
    let mut itmp2: i32 = 0;
    let mut j: i32 = 0;
    let mut jblk: i32 = 0;
    let mut k: i32 = 0;
    let mut k2: i32 = 0;
    let mut ktot: i32 = 0;
    let mut ktot2: i32 = 0;
    let mut nclus: i32 = 0;
    let mut ndepth: i32 = 0;
    let mut ndone: i32 = 0;
    let mut newcls: i32 = 0;
    let mut newfrs: i32 = 0;
    let mut newftt: i32 = 0;
    let mut newlst: i32 = 0;
    let mut newsiz: i32 = 0;
    let mut oldcls: i32 = 0;
    let mut oldfst: i32 = 0;
    let mut oldien: i32 = 0;
    let mut oldlst: i32 = 0;
    let mut oldncl: i32 = 0;
    let mut p: i32 = 0;
    let mut parity: i32 = 0;
    let mut q: i32 = 0;
    let mut wbegin: i32 = 0;
    let mut wend: i32 = 0;
    let mut zfrom: i32 = 0;
    let mut zto: i32 = 0;
    let mut eps: f64 = zero;
    let mut gap: f64 = zero;
    let mut gap2: f64 = zero;
    let mut lambda: f64 = zero;
    let mut lambda2: f64 = zero;
    let mut mgstol: f64 = zero;
    let mut mingma: f64 = zero;
    let mut mingma2: f64 = zero;
    let mut minrgp: f64 = zero;
    let mut nrminv: f64 = zero;
    let mut nrminv2: f64 = zero;
    let mut relgap: f64 = zero;
    let mut reltol: f64 = zero;
    let mut resid: f64 = zero;
    let mut resid2: f64 = zero;
    let mut rqcorr: f64 = zero;
    let mut rqcorr2: f64 = zero;
    let mut sigma: f64 = zero;
    let mut tmp: f64 = zero;
    let mut tmp2: f64 = zero;
    let mut ztz: f64 = zero;
    let mut ztz2: f64 = zero;
    let mut temp_s: Fa<i32> = FortranArray::new(&vec![0; (1) as usize], &[(1) as usize]);
    let temp = &mut temp_s;
    let mut iseed_s: Fa<i32> = FortranArray::new(&vec![0; (4) as usize], &[(4) as usize]);
    let iseed = &mut iseed_s;
    iseed[1_i32] = 1;
    iseed[2_i32] = 13;
    iseed[3_i32] = 257;
    iseed[4_i32] = 2047;
    inderr = n;
    indld = (2 * n);
    indlld = (3 * n);
    indgap = (4 * n);
    indwrk = ((5 * n) + 1);
    iindr = n;
    iindc1 = (2 * n);
    iindc2 = (3 * n);
    iindwk = ((4 * n) + 1);
    eps = dlamch(MachineParam::Precision);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            iwork[i] = 0;

            i += st_;
        }
    }
    {
        dlaset(None, n, m, zero, zero, z, ldz);
    }
    mgstol = (lit(100.0) * eps);
    ibegin = 1;
    wbegin = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, iblock[m], 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            iend = isplit[jblk];
            wend = (wbegin - 1);
            'l171: loop {
                if (wend < m) {
                    if (iblock[(wend + 1)] == jblk) {
                        wend = (wend + 1);
                        continue 'l171;
                    }
                }
                break 'l171;
            }
            'l170: {
                if (wend < wbegin) {
                    ibegin = (iend + 1);
                    break 'l170;
                }
                if (ibegin == iend) {
                    z[(ibegin, wbegin)] = one;
                    isuppz[((2 * wbegin) - 1)] = ibegin;
                    isuppz[(2 * wbegin)] = ibegin;
                    ibegin = (iend + 1);
                    wbegin = (wend + 1);
                    break 'l170;
                }
                oldien = (ibegin - 1);
                in_ = (iend - oldien);
                reltol = fmin(lit(0.001), (one / fr(in_)));
                im = ((wend - wbegin) + 1);
                {
                    let w2_ = vwin(
                        w,
                        (wbegin - 1),
                        i32::min(
                            i32::min(w.len() as i32 - (wbegin - 1), cap_),
                            i32::max(1, 1 + ((im) - 1) * i32::abs((1))),
                        ),
                    );
                    dcopy(im, &w2_, 1, work, 1);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (im - 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[(inderr + i)] = (eps * (work[i]).abs());
                        work[(indgap + i)] = (work[(i + 1)] - work[i]);

                        i += st_;
                    }
                }
                work[(inderr + im)] = (eps * (work[im]).abs());
                work[(indgap + im)] = fmax((work[im]).abs(), eps);
                ndone = 0;
                ndepth = 0;
                parity = 1;
                nclus = 1;
                iwork[(iindc1 + 1)] = 1;
                iwork[(iindc1 + 2)] = im;
                'l40: loop {
                    if ((ndone < im) && (ndepth <= (4 * n))) {
                        if (ndepth == 0) {
                            rep = 'T';
                        } else {
                            rep = 'L';
                        }
                        oldncl = nclus;
                        nclus = 0;
                        parity = (1 - parity);
                        if (parity == 0) {
                            oldcls = iindc1;
                            newcls = iindc2;
                        } else {
                            oldcls = iindc2;
                            newcls = iindc1;
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, oldncl, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                j = (oldcls + (2 * i));
                                oldfst = iwork[(j - 1)];
                                oldlst = iwork[j];
                                if (ndepth > 0) {
                                    j = ((wbegin + oldfst) - 1);
                                    {
                                        let w2_ = vwin(
                                            z,
                                            (ibegin - 1 + (j - 1) * (z.get_shape()[0] as i32)),
                                            i32::min(
                                                i32::min(
                                                    z.len() as i32
                                                        - (ibegin - 1
                                                            + (j - 1) * (z.get_shape()[0] as i32)),
                                                    cap_,
                                                ),
                                                i32::max(1, 1 + ((in_) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_n = (1 + (((in_) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            d,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        dcopy(in_, &w2_, 1, &mut w4_, 1);
                                        vput_(
                                            d,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let w2_ = vwin(
                                            z,
                                            (ibegin - 1
                                                + ((j + 1) - 1) * (z.get_shape()[0] as i32)),
                                            i32::min(
                                                i32::min(
                                                    z.len() as i32
                                                        - (ibegin - 1
                                                            + ((j + 1) - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                    cap_,
                                                ),
                                                i32::max(1, 1 + ((in_ - 1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_n = (1 + (((in_ - 1) - 1) * i32::abs((1)))).max(1);
                                        let mut w4_ = vwin(
                                            l,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_ - 1) - 1) * i32::abs((1))),
                                            ),
                                        );
                                        let w4_o = w4_.clone();
                                        dcopy((in_ - 1), &w2_, 1, &mut w4_, 1);
                                        vput_(
                                            l,
                                            (ibegin - 1),
                                            i32::min(
                                                w4_n,
                                                i32::max(1, 1 + ((in_ - 1) - 1) * i32::abs((1))),
                                            ),
                                            &w4_,
                                            &w4_o,
                                        );
                                    }
                                    {
                                        let (w2_ld, w2_c) = (
                                            (ldz).max(1),
                                            (((i32::min(
                                                z.len() as i32
                                                    - (ibegin - 1
                                                        + (j - 1) * (z.get_shape()[0] as i32)),
                                                cap_,
                                            ))
                                            .max(1)
                                                + (ldz).max(1)
                                                - 1)
                                                / (ldz).max(1))
                                            .max(1),
                                        );
                                        let mut w2_ = mwin(
                                            z,
                                            (ibegin - 1 + (j - 1) * (z.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(w2_c, i32::max(1, (2))),
                                        );
                                        let w2_o = w2_.clone();
                                        dlaset(None, in_, 2, zero, zero, &mut w2_, ldz);
                                        mput_(
                                            z,
                                            (ibegin - 1 + (j - 1) * (z.get_shape()[0] as i32)),
                                            w2_ld,
                                            i32::min(w2_c, i32::max(1, (2))),
                                            &w2_,
                                            &w2_o,
                                        );
                                    }
                                }
                                k = ibegin;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (in_ - 1), 1);
                                    j = lo_;
                                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                        tmp = (d[k] * l[k]);
                                        work[(indld + j)] = tmp;
                                        work[(indlld + j)] = (tmp * l[k]);
                                        k = (k + 1);

                                        j += st_;
                                    }
                                }
                                if (ndepth > 0) {
                                    p = indexw[((wbegin - 1) + oldfst)];
                                    q = indexw[((wbegin - 1) + oldlst)];
                                    {
                                        let w2_ = vwin(
                                            d,
                                            (ibegin - 1),
                                            i32::min(d.len() as i32 - (ibegin - 1), cap_),
                                        );
                                        let w4_ = vwin(
                                            l,
                                            (ibegin - 1),
                                            i32::min(l.len() as i32 - (ibegin - 1), cap_),
                                        );
                                        let w6_ = vwin(
                                            work,
                                            ((indld + 1) - 1),
                                            i32::min(work.len() as i32 - ((indld + 1) - 1), cap_),
                                        );
                                        let w8_ = vwin(
                                            work,
                                            ((indlld + 1) - 1),
                                            i32::min(work.len() as i32 - ((indlld + 1) - 1), cap_),
                                        );
                                        let w10_n = (i32::min(
                                            work.len() as i32 - ((indgap + 1) - 1),
                                            cap_,
                                        ))
                                        .max(1);
                                        let mut w10_ = vwin(work, ((indgap + 1) - 1), w10_n);
                                        let w10_o = w10_.clone();
                                        let w12_n = (i32::min(
                                            work.len() as i32 - ((inderr + 1) - 1),
                                            cap_,
                                        ))
                                        .max(1);
                                        let mut w12_ = vwin(work, ((inderr + 1) - 1), w12_n);
                                        let w12_o = w12_.clone();
                                        let w14_n = (i32::min(
                                            work.len() as i32 - ((indwrk + in_) - 1),
                                            cap_,
                                        ))
                                        .max(1);
                                        let mut w14_ = vwin(work, ((indwrk + in_) - 1), w14_n);
                                        let w14_o = w14_.clone();
                                        let w16_n =
                                            (i32::min(iwork.len() as i32 - (iindwk - 1), cap_))
                                                .max(1);
                                        let mut w16_ = vwin(iwork, (iindwk - 1), w16_n);
                                        let w16_o = w16_.clone();
                                        let t_ = dlarrb_tgk(
                                            in_,
                                            &w2_,
                                            &w4_,
                                            &w6_,
                                            &w8_,
                                            p,
                                            q,
                                            reltol,
                                            (lit(4.0) * eps),
                                            (p - oldfst),
                                            work,
                                            &mut w10_,
                                            &mut w12_,
                                            &mut w14_,
                                            &mut w16_,
                                        )?;
                                        iinfo = t_;
                                        vput_(work, ((indgap + 1) - 1), w10_n, &w10_, &w10_o);
                                        vput_(work, ((inderr + 1) - 1), w12_n, &w12_, &w12_o);
                                        vput_(work, ((indwrk + in_) - 1), w14_n, &w14_, &w14_o);
                                        vput_(iwork, (iindwk - 1), w16_n, &w16_, &w16_o);
                                    }
                                    if (iinfo != 0) {
                                        info = 3;
                                        {
                                            return Ok(info);
                                        }
                                    }
                                }
                                newfrs = oldfst;
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (oldfst, oldlst, 1);
                                    j = lo_;
                                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                        'l140: {
                                            if ((j == oldlst)
                                                || (work[(indgap + j)]
                                                    >= (reltol * (work[j]).abs())))
                                            {
                                                newlst = j;
                                            } else {
                                                relgap = (work[(indgap + j)] / (work[j]).abs());
                                                if (j == newfrs) {
                                                    minrgp = relgap;
                                                } else {
                                                    minrgp = fmin(minrgp, relgap);
                                                }
                                                break 'l140;
                                            }
                                            newsiz = ((newlst - newfrs) + 1);
                                            newftt = ((wbegin + newfrs) - 1);
                                            nomgs = (((newsiz == 1) || (newsiz > 1))
                                                || (minrgp < mgstol));
                                            if ((newsiz > 1) && nomgs) {
                                                {
                                                    let w2_ = vwin(
                                                        d,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            d.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w4_ = vwin(
                                                        l,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            l.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w6_ = vwin(
                                                        work,
                                                        ((indld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w8_ = vwin(
                                                        work,
                                                        ((indlld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indlld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w10_n = (i32::min(
                                                        z.len() as i32
                                                            - (ibegin - 1
                                                                + (newftt - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w10_ = vwin(
                                                        z,
                                                        (ibegin - 1
                                                            + (newftt - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w10_n,
                                                    );
                                                    let w10_o = w10_.clone();
                                                    let w12_n = (i32::min(
                                                        z.len() as i32
                                                            - (ibegin - 1
                                                                + ((newftt + 1) - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w12_ = vwin(
                                                        z,
                                                        (ibegin - 1
                                                            + ((newftt + 1) - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                    );
                                                    let w12_o = w12_.clone();
                                                    let w14_n = (i32::min(
                                                        work.len() as i32 - (indwrk - 1),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w14_ = vwin(work, (indwrk - 1), w14_n);
                                                    let w14_o = w14_.clone();
                                                    let t_ = dlarrf_tgk(
                                                        rep, in_, &w2_, &w4_, &w6_, &w8_, newfrs,
                                                        newlst, work, &mut sigma, &mut w10_,
                                                        &mut w12_, &mut w14_, iseed,
                                                    )?;
                                                    info = t_;
                                                    vput_(
                                                        z,
                                                        (ibegin - 1
                                                            + (newftt - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w10_n,
                                                        &w10_,
                                                        &w10_o,
                                                    );
                                                    vput_(
                                                        z,
                                                        (ibegin - 1
                                                            + ((newftt + 1) - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                        &w12_,
                                                        &w12_o,
                                                    );
                                                    vput_(work, (indwrk - 1), w14_n, &w14_, &w14_o);
                                                }
                                                if (info == 0) {
                                                    tmp = (eps * ((sigma).abs()));
                                                    {
                                                        let (lo_, hi_, st_): (i32, i32, i32) =
                                                            (newfrs, newlst, 1);
                                                        k = lo_;
                                                        while (st_ > 0 && k <= hi_)
                                                            || (st_ < 0 && k >= hi_)
                                                        {
                                                            work[k] = (work[k] - sigma);
                                                            work[(indgap + k)] =
                                                                fmax(work[(indgap + k)], tmp);
                                                            work[(inderr + k)] =
                                                                (work[(inderr + k)] + tmp);

                                                            k += st_;
                                                        }
                                                    }
                                                    nclus = (nclus + 1);
                                                    k = (newcls + (2 * nclus));
                                                    iwork[(k - 1)] = newfrs;
                                                    iwork[k] = newlst;
                                                } else {
                                                    info = 0;
                                                    if (minrgp >= mgstol) {
                                                        info = 3;
                                                        {
                                                            return Ok(info);
                                                        }
                                                    } else if (rep == 'T') {
                                                        info = 2;
                                                        {
                                                            return Ok(info);
                                                        }
                                                    } else {
                                                        work[indwrk] = d[ibegin];
                                                        {
                                                            let (lo_, hi_, st_): (i32, i32, i32) =
                                                                (1, (in_ - 1), 1);
                                                            k = lo_;
                                                            while (st_ > 0 && k <= hi_)
                                                                || (st_ < 0 && k >= hi_)
                                                            {
                                                                work[(indwrk + k)] = (d
                                                                    [(ibegin + k)]
                                                                    + work[(indlld + k)]);

                                                                k += st_;
                                                            }
                                                        }
                                                        {
                                                            let (lo_, hi_, st_): (i32, i32, i32) =
                                                                (1, newsiz, 1);
                                                            k = lo_;
                                                            while (st_ > 0 && k <= hi_)
                                                                || (st_ < 0 && k >= hi_)
                                                            {
                                                                iwork[((iindwk + k) - 1)] = 1;

                                                                k += st_;
                                                            }
                                                        }
                                                        {
                                                            let (lo_, hi_, st_): (i32, i32, i32) =
                                                                (newfrs, newlst, 1);
                                                            k = lo_;
                                                            while (st_ > 0 && k <= hi_)
                                                                || (st_ < 0 && k >= hi_)
                                                            {
                                                                isuppz[((2 * (oldien + k)) - 1)] =
                                                                    1;
                                                                isuppz[(2 * (oldien + k))] = in_;

                                                                k += st_;
                                                            }
                                                        }
                                                        temp[1_i32] = in_;
                                                        {
                                                            let w2_ = vwin(
                                                                work,
                                                                (indwrk - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - (indwrk - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let w4_ = vwin(
                                                                work,
                                                                ((indld + 1) - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - ((indld + 1) - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_) - 1),
                                                                ),
                                                            );
                                                            let w6_ = vwin(
                                                                work,
                                                                (newfrs - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - (newfrs - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let w8_ = vwin(
                                                                iwork,
                                                                (iindwk - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        iwork.len() as i32
                                                                            - (iindwk - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let w10_ = vwin(
                                                                temp,
                                                                (1 - 1),
                                                                i32::min(
                                                                    i32::min(
                                                                        temp.len() as i32 - (1 - 1),
                                                                        cap_,
                                                                    ),
                                                                    i32::max(1, (in_)),
                                                                ),
                                                            );
                                                            let (w12_ld, w12_c) = (
                                                                (ldz).max(1),
                                                                (((i32::min(
                                                                    z.len() as i32
                                                                        - (ibegin - 1
                                                                            + (newftt - 1)
                                                                                * (z.get_shape()[0]
                                                                                    as i32)),
                                                                    cap_,
                                                                ))
                                                                .max(1)
                                                                    + (ldz).max(1)
                                                                    - 1)
                                                                    / (ldz).max(1))
                                                                .max(1),
                                                            );
                                                            let mut w12_ = mwin(
                                                                z,
                                                                (ibegin - 1
                                                                    + (newftt - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                w12_ld,
                                                                i32::min(
                                                                    w12_c,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                            );
                                                            let w12_o = w12_.clone();
                                                            let w14_n = (i32::min(
                                                                work.len() as i32
                                                                    - ((indwrk + in_) - 1),
                                                                cap_,
                                                            ))
                                                            .max(1);
                                                            let mut w14_ = vwin(
                                                                work,
                                                                ((indwrk + in_) - 1),
                                                                i32::min(
                                                                    w14_n,
                                                                    i32::max(1, 5 * (in_)),
                                                                ),
                                                            );
                                                            let w14_o = w14_.clone();
                                                            let w16_n = (i32::min(
                                                                iwork.len() as i32
                                                                    - ((iindwk + in_) - 1),
                                                                cap_,
                                                            ))
                                                            .max(1);
                                                            let mut w16_ = vwin(
                                                                iwork,
                                                                ((iindwk + in_) - 1),
                                                                i32::min(w16_n, i32::max(1, (in_))),
                                                            );
                                                            let w16_o = w16_.clone();
                                                            let w18_n = (newsiz).max(1);
                                                            let mut w18_ = vwin(
                                                                iwork,
                                                                ((iindwk + (2 * in_)) - 1),
                                                                i32::min(
                                                                    w18_n,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                            );
                                                            let w18_o = w18_.clone();
                                                            let r_ = dstein(
                                                                in_, &w2_, &w4_, newsiz, &w6_,
                                                                &w8_, &w10_, &mut w12_, ldz,
                                                                &mut w14_, &mut w16_, &mut w18_,
                                                            )?;
                                                            iinfo = r_;
                                                            mput_(
                                                                z,
                                                                (ibegin - 1
                                                                    + (newftt - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                w12_ld,
                                                                i32::min(
                                                                    w12_c,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                                &w12_,
                                                                &w12_o,
                                                            );
                                                            vput_(
                                                                work,
                                                                ((indwrk + in_) - 1),
                                                                i32::min(
                                                                    w14_n,
                                                                    i32::max(1, 5 * (in_)),
                                                                ),
                                                                &w14_,
                                                                &w14_o,
                                                            );
                                                            vput_(
                                                                iwork,
                                                                ((iindwk + in_) - 1),
                                                                i32::min(w16_n, i32::max(1, (in_))),
                                                                &w16_,
                                                                &w16_o,
                                                            );
                                                            vput_(
                                                                iwork,
                                                                ((iindwk + (2 * in_)) - 1),
                                                                i32::min(
                                                                    w18_n,
                                                                    i32::max(1, (newsiz)),
                                                                ),
                                                                &w18_,
                                                                &w18_o,
                                                            );
                                                        }
                                                        if (iinfo != 0) {
                                                            info = 2;
                                                            {
                                                                return Ok(info);
                                                            }
                                                        }
                                                        ndone = (ndone + newsiz);
                                                    }
                                                }
                                            } else if (newsiz > 1) {
                                                ktot = newftt;
                                                {
                                                    let (lo_, hi_, st_): (i32, i32, i32) =
                                                        (newfrs, newlst, 1);
                                                    k = lo_;
                                                    while (st_ > 0 && k <= hi_)
                                                        || (st_ < 0 && k >= hi_)
                                                    {
                                                        iter = 0;
                                                        'l90: loop {
                                                            lambda = work[k];
                                                            {
                                                                let w2_ = vwin(
                                                                    d,
                                                                    (ibegin - 1),
                                                                    i32::min(
                                                                        d.len() as i32
                                                                            - (ibegin - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w4_ = vwin(
                                                                    l,
                                                                    (ibegin - 1),
                                                                    i32::min(
                                                                        l.len() as i32
                                                                            - (ibegin - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w6_ = vwin(
                                                                    work,
                                                                    ((indld + 1) - 1),
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - ((indld + 1) - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w8_ = vwin(
                                                                    work,
                                                                    ((indlld + 1) - 1),
                                                                    i32::min(
                                                                        work.len() as i32
                                                                            - ((indlld + 1) - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w10_ = vwin(
                                                                    gersch,
                                                                    (((2 * oldien) + 1) - 1),
                                                                    i32::min(
                                                                        gersch.len() as i32
                                                                            - (((2 * oldien) + 1)
                                                                                - 1),
                                                                        cap_,
                                                                    ),
                                                                );
                                                                let w12_n = (i32::min(
                                                                    z.len() as i32
                                                                        - (ibegin - 1
                                                                            + (ktot - 1)
                                                                                * (z.get_shape()[0]
                                                                                    as i32)),
                                                                    cap_,
                                                                ))
                                                                .max(1);
                                                                let mut w12_ = vwin(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (ktot - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    w12_n,
                                                                );
                                                                let w12_o = w12_.clone();
                                                                let mut t13_ =
                                                                    iwork[(iindr + ktot)];
                                                                let w15_n = (i32::min(
                                                                    isuppz.len() as i32
                                                                        - (((2 * ktot) - 1) - 1),
                                                                    cap_,
                                                                ))
                                                                .max(1);
                                                                let mut w15_ = vwin(
                                                                    isuppz,
                                                                    (((2 * ktot) - 1) - 1),
                                                                    w15_n,
                                                                );
                                                                let w15_o = w15_.clone();
                                                                let w17_n = (i32::min(
                                                                    work.len() as i32
                                                                        - (indwrk - 1),
                                                                    cap_,
                                                                ))
                                                                .max(1);
                                                                let mut w17_ =
                                                                    vwin(work, (indwrk - 1), w17_n);
                                                                let w17_o = w17_.clone();
                                                                dlar1v_tgk(
                                                                    rep,
                                                                    in_,
                                                                    1,
                                                                    in_,
                                                                    lambda,
                                                                    &w2_,
                                                                    &w4_,
                                                                    &w6_,
                                                                    &w8_,
                                                                    w[((wbegin + k) - 1)],
                                                                    &w10_,
                                                                    &mut w12_,
                                                                    &mut ztz,
                                                                    &mut mingma,
                                                                    &mut t13_,
                                                                    &mut w15_,
                                                                    &mut w17_,
                                                                )?;
                                                                vput_(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (ktot - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    w12_n,
                                                                    &w12_,
                                                                    &w12_o,
                                                                );
                                                                iwork[(iindr + ktot)] = t13_;
                                                                vput_(
                                                                    isuppz,
                                                                    (((2 * ktot) - 1) - 1),
                                                                    w15_n,
                                                                    &w15_,
                                                                    &w15_o,
                                                                );
                                                                vput_(
                                                                    work,
                                                                    (indwrk - 1),
                                                                    w17_n,
                                                                    &w17_,
                                                                    &w17_o,
                                                                );
                                                            }
                                                            tmp = (one / ztz);
                                                            nrminv = (tmp).sqrt();
                                                            resid = ((mingma).abs() * nrminv);
                                                            rqcorr = (mingma * tmp);
                                                            if (k == in_) {
                                                                gap = work[((indgap + k) - 1)];
                                                            } else if (k == 1) {
                                                                gap = work[(indgap + k)];
                                                            } else {
                                                                gap = fmin(
                                                                    work[((indgap + k) - 1)],
                                                                    work[(indgap + k)],
                                                                );
                                                            }
                                                            iter = (iter + 1);
                                                            if ((resid > (tol * gap))
                                                                && ((rqcorr).abs()
                                                                    > ((lit(4.0) * eps)
                                                                        * (lambda).abs())))
                                                            {
                                                                work[k] = (lambda + rqcorr);
                                                                if (iter < 8) {
                                                                    continue 'l90;
                                                                }
                                                            }
                                                            break 'l90;
                                                        }
                                                        iwork[ktot] = 1;
                                                        if (newsiz == 1) {
                                                            ndone = (ndone + 1);
                                                        }
                                                        zfrom = isuppz[((2 * ktot) - 1)];
                                                        zto = isuppz[(2 * ktot)];
                                                        {
                                                            let w2_n = (1
                                                                + ((((zto - zfrom) + 1) - 1)
                                                                    * i32::abs((1))))
                                                            .max(1);
                                                            let mut w2_ = vwin(
                                                                z,
                                                                (((ibegin + zfrom) - 1) - 1
                                                                    + (ktot - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                i32::min(
                                                                    w2_n,
                                                                    i32::max(
                                                                        1,
                                                                        1 + (((zto - zfrom) + 1)
                                                                            - 1)
                                                                            * i32::abs((1)),
                                                                    ),
                                                                ),
                                                            );
                                                            let w2_o = w2_.clone();
                                                            dscal(
                                                                ((zto - zfrom) + 1),
                                                                nrminv,
                                                                &mut w2_,
                                                                1,
                                                            );
                                                            vput_(
                                                                z,
                                                                (((ibegin + zfrom) - 1) - 1
                                                                    + (ktot - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                                i32::min(
                                                                    w2_n,
                                                                    i32::max(
                                                                        1,
                                                                        1 + (((zto - zfrom) + 1)
                                                                            - 1)
                                                                            * i32::abs((1)),
                                                                    ),
                                                                ),
                                                                &w2_,
                                                                &w2_o,
                                                            );
                                                        }
                                                        ktot = (ktot + 1);

                                                        k += st_;
                                                    }
                                                }
                                                if (newsiz > 1) {
                                                    itmp1 = isuppz[((2 * newftt) - 1)];
                                                    itmp2 = isuppz[(2 * newftt)];
                                                    ktot = (oldien + newlst);
                                                    {
                                                        let (lo_, hi_, st_): (i32, i32, i32) =
                                                            ((newftt + 1), ktot, 1);
                                                        p = lo_;
                                                        while (st_ > 0 && p <= hi_)
                                                            || (st_ < 0 && p >= hi_)
                                                        {
                                                            {
                                                                let (lo_, hi_, st_): (
                                                                    i32,
                                                                    i32,
                                                                    i32,
                                                                ) = (newftt, (p - 1), 1);
                                                                q = lo_;
                                                                while (st_ > 0 && q <= hi_)
                                                                    || (st_ < 0 && q >= hi_)
                                                                {
                                                                    tmp = -({
                                                                        let w2_ = vwin(z, (ibegin - 1 + (p - 1) * (z.get_shape()[0] as i32)), i32::min(i32::min(z.len() as i32 - (ibegin - 1 + (p - 1) * (z.get_shape()[0] as i32)), cap_), i32::max(1, 1+((in_)-1)*i32::abs((1)))));
                                                                        let w4_ = vwin(z, (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), i32::min(i32::min(z.len() as i32 - (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), cap_), i32::max(1, 1+((in_)-1)*i32::abs((1)))));
                                                                        let r_ = ddot(
                                                                            in_, &w2_, 1, &w4_, 1,
                                                                        );
                                                                        r_
                                                                    });
                                                                    {
                                                                        let w2_ = vwin(z, (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), i32::min(i32::min(z.len() as i32 - (ibegin - 1 + (q - 1) * (z.get_shape()[0] as i32)), cap_), i32::max(1, 1+((in_)-1)*i32::abs((1)))));
                                                                        let w4_n = (1
                                                                            + (((in_) - 1)
                                                                                * i32::abs((1))))
                                                                        .max(1);
                                                                        let mut w4_ = vwin(
                                                                            z,
                                                                            (ibegin - 1
                                                                                + (p - 1)
                                                                                    * (z.get_shape()
                                                                                        [0]
                                                                                        as i32)),
                                                                            i32::min(
                                                                                w4_n,
                                                                                i32::max(
                                                                                    1,
                                                                                    1 + ((in_) - 1)
                                                                                        * i32::abs(
                                                                                            (1),
                                                                                        ),
                                                                                ),
                                                                            ),
                                                                        );
                                                                        let w4_o = w4_.clone();
                                                                        daxpy(
                                                                            in_, tmp, &w2_, 1,
                                                                            &mut w4_, 1,
                                                                        );
                                                                        vput_(
                                                                            z,
                                                                            (ibegin - 1
                                                                                + (p - 1)
                                                                                    * (z.get_shape()
                                                                                        [0]
                                                                                        as i32)),
                                                                            i32::min(
                                                                                w4_n,
                                                                                i32::max(
                                                                                    1,
                                                                                    1 + ((in_) - 1)
                                                                                        * i32::abs(
                                                                                            (1),
                                                                                        ),
                                                                                ),
                                                                            ),
                                                                            &w4_,
                                                                            &w4_o,
                                                                        );
                                                                    }

                                                                    q += st_;
                                                                }
                                                            }
                                                            tmp = (one
                                                                / {
                                                                    let w2_ = vwin(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (p - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    i32::min(
                                                                        i32::min(z.len() as i32
                                                                            - (ibegin - 1
                                                                                + (p - 1)
                                                                                    * (z.get_shape()
                                                                                        [0]
                                                                                        as i32)), cap_),
                                                                        i32::max(
                                                                            1,
                                                                            1 + ((in_) - 1)
                                                                                * i32::abs((1)),
                                                                        ),
                                                                    ),
                                                                );
                                                                    let r_ = dnrm2(in_, &w2_, 1);
                                                                    r_
                                                                });
                                                            {
                                                                let w2_n = (1
                                                                    + (((in_) - 1)
                                                                        * i32::abs((1))))
                                                                .max(1);
                                                                let mut w2_ = vwin(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (p - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    i32::min(
                                                                        w2_n,
                                                                        i32::max(
                                                                            1,
                                                                            1 + ((in_) - 1)
                                                                                * i32::abs((1)),
                                                                        ),
                                                                    ),
                                                                );
                                                                let w2_o = w2_.clone();
                                                                dscal(in_, tmp, &mut w2_, 1);
                                                                vput_(
                                                                    z,
                                                                    (ibegin - 1
                                                                        + (p - 1)
                                                                            * (z.get_shape()[0]
                                                                                as i32)),
                                                                    i32::min(
                                                                        w2_n,
                                                                        i32::max(
                                                                            1,
                                                                            1 + ((in_) - 1)
                                                                                * i32::abs((1)),
                                                                        ),
                                                                    ),
                                                                    &w2_,
                                                                    &w2_o,
                                                                );
                                                            }
                                                            itmp1 =
                                                                imin(itmp1, isuppz[((2 * p) - 1)]);
                                                            itmp2 = imax(itmp2, isuppz[(2 * p)]);

                                                            p += st_;
                                                        }
                                                    }
                                                    {
                                                        let (lo_, hi_, st_): (i32, i32, i32) =
                                                            (newftt, ktot, 1);
                                                        p = lo_;
                                                        while (st_ > 0 && p <= hi_)
                                                            || (st_ < 0 && p >= hi_)
                                                        {
                                                            isuppz[((2 * p) - 1)] = itmp1;
                                                            isuppz[(2 * p)] = itmp2;

                                                            p += st_;
                                                        }
                                                    }
                                                    ndone = (ndone + newsiz);
                                                }
                                            } else {
                                                iwork[newftt] = -(1);
                                            }
                                            newfrs = (j + 1);
                                        }

                                        j += st_;
                                    }
                                }
                                k = oldfst;
                                'l141: loop {
                                    if (k <= oldlst) {
                                        ktot = ((wbegin + k) - 1);
                                        if (iwork[ktot] != -(1)) {
                                            k = (k + 1);
                                            continue 'l141;
                                        }
                                        k2 = (k + 1);
                                        if (k2 <= oldlst) {
                                            ktot2 = ((wbegin + k2) - 1);
                                        } else {
                                            ktot2 = 0;
                                        }
                                        ktot2ok = false;
                                        if (ktot2 > 0) {
                                            if (iwork[ktot2] == -(1)) {
                                                ktot2ok = true;
                                            }
                                        }
                                        if ktot2ok {
                                            iter = 0;
                                            iter2 = 0;
                                            done1 = false;
                                            done2 = false;
                                            'l142: loop {
                                                lambda = work[k];
                                                lambda2 = work[k2];
                                                if !(done1) {
                                                    {
                                                        let w2_ = vwin(
                                                            d,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                d.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w4_ = vwin(
                                                            l,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                l.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w6_ = vwin(
                                                            work,
                                                            ((indld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w8_ = vwin(
                                                            work,
                                                            ((indlld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indlld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w10_ = vwin(
                                                            gersch,
                                                            (((2 * oldien) + 1) - 1),
                                                            i32::min(
                                                                gersch.len() as i32
                                                                    - (((2 * oldien) + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w12_n = (i32::min(
                                                            z.len() as i32
                                                                - (ibegin - 1
                                                                    + (ktot - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w12_ = vwin(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                        );
                                                        let w12_o = w12_.clone();
                                                        let mut t13_ = iwork[(iindr + ktot)];
                                                        let w15_n = (i32::min(
                                                            isuppz.len() as i32
                                                                - (((2 * ktot) - 1) - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w15_ = vwin(
                                                            isuppz,
                                                            (((2 * ktot) - 1) - 1),
                                                            w15_n,
                                                        );
                                                        let w15_o = w15_.clone();
                                                        let w17_n = (i32::min(
                                                            work.len() as i32 - (indwrk - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w17_ =
                                                            vwin(work, (indwrk - 1), w17_n);
                                                        let w17_o = w17_.clone();
                                                        dlar1v_tgk(
                                                            rep,
                                                            in_,
                                                            1,
                                                            in_,
                                                            lambda,
                                                            &w2_,
                                                            &w4_,
                                                            &w6_,
                                                            &w8_,
                                                            w[((wbegin + k) - 1)],
                                                            &w10_,
                                                            &mut w12_,
                                                            &mut ztz,
                                                            &mut mingma,
                                                            &mut t13_,
                                                            &mut w15_,
                                                            &mut w17_,
                                                        )?;
                                                        vput_(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                            &w12_,
                                                            &w12_o,
                                                        );
                                                        iwork[(iindr + ktot)] = t13_;
                                                        vput_(
                                                            isuppz,
                                                            (((2 * ktot) - 1) - 1),
                                                            w15_n,
                                                            &w15_,
                                                            &w15_o,
                                                        );
                                                        vput_(
                                                            work,
                                                            (indwrk - 1),
                                                            w17_n,
                                                            &w17_,
                                                            &w17_o,
                                                        );
                                                    }
                                                }
                                                if !(done2) {
                                                    {
                                                        let w2_ = vwin(
                                                            d,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                d.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w4_ = vwin(
                                                            l,
                                                            (ibegin - 1),
                                                            i32::min(
                                                                l.len() as i32 - (ibegin - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w6_ = vwin(
                                                            work,
                                                            ((indld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w8_ = vwin(
                                                            work,
                                                            ((indlld + 1) - 1),
                                                            i32::min(
                                                                work.len() as i32
                                                                    - ((indlld + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w10_ = vwin(
                                                            gersch,
                                                            (((2 * oldien) + 1) - 1),
                                                            i32::min(
                                                                gersch.len() as i32
                                                                    - (((2 * oldien) + 1) - 1),
                                                                cap_,
                                                            ),
                                                        );
                                                        let w12_n = (i32::min(
                                                            z.len() as i32
                                                                - (ibegin - 1
                                                                    + (ktot2 - 1)
                                                                        * (z.get_shape()[0]
                                                                            as i32)),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w12_ = vwin(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot2 - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                        );
                                                        let w12_o = w12_.clone();
                                                        let mut t13_ = iwork[(iindr + ktot2)];
                                                        let w15_n = (i32::min(
                                                            isuppz.len() as i32
                                                                - (((2 * ktot2) - 1) - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w15_ = vwin(
                                                            isuppz,
                                                            (((2 * ktot2) - 1) - 1),
                                                            w15_n,
                                                        );
                                                        let w15_o = w15_.clone();
                                                        let w17_n = (i32::min(
                                                            work.len() as i32
                                                                - ((indwrk + (4 * in_)) - 1),
                                                            cap_,
                                                        ))
                                                        .max(1);
                                                        let mut w17_ = vwin(
                                                            work,
                                                            ((indwrk + (4 * in_)) - 1),
                                                            w17_n,
                                                        );
                                                        let w17_o = w17_.clone();
                                                        dlar1v_tgk(
                                                            rep,
                                                            in_,
                                                            1,
                                                            in_,
                                                            lambda2,
                                                            &w2_,
                                                            &w4_,
                                                            &w6_,
                                                            &w8_,
                                                            w[((wbegin + k2) - 1)],
                                                            &w10_,
                                                            &mut w12_,
                                                            &mut ztz2,
                                                            &mut mingma2,
                                                            &mut t13_,
                                                            &mut w15_,
                                                            &mut w17_,
                                                        )?;
                                                        vput_(
                                                            z,
                                                            (ibegin - 1
                                                                + (ktot2 - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                            w12_n,
                                                            &w12_,
                                                            &w12_o,
                                                        );
                                                        iwork[(iindr + ktot2)] = t13_;
                                                        vput_(
                                                            isuppz,
                                                            (((2 * ktot2) - 1) - 1),
                                                            w15_n,
                                                            &w15_,
                                                            &w15_o,
                                                        );
                                                        vput_(
                                                            work,
                                                            ((indwrk + (4 * in_)) - 1),
                                                            w17_n,
                                                            &w17_,
                                                            &w17_o,
                                                        );
                                                    }
                                                }
                                                if !(done1) {
                                                    tmp = (one / ztz);
                                                    nrminv = (tmp).sqrt();
                                                    resid = ((mingma).abs() * nrminv);
                                                    rqcorr = (mingma * tmp);
                                                    if (k == in_) {
                                                        gap = work[((indgap + k) - 1)];
                                                    } else if (k == 1) {
                                                        gap = work[(indgap + k)];
                                                    } else {
                                                        gap = fmin(
                                                            work[((indgap + k) - 1)],
                                                            work[(indgap + k)],
                                                        );
                                                    }
                                                    iter = (iter + 1);
                                                    done1 = true;
                                                    if ((resid > (tol * gap))
                                                        && ((rqcorr).abs()
                                                            > ((lit(4.0) * eps) * (lambda).abs())))
                                                    {
                                                        work[k] = (lambda + rqcorr);
                                                        if (iter < 8) {
                                                            done1 = false;
                                                        }
                                                    }
                                                }
                                                if !(done2) {
                                                    tmp2 = (one / ztz2);
                                                    nrminv2 = (tmp2).sqrt();
                                                    resid2 = ((mingma2).abs() * nrminv2);
                                                    rqcorr2 = (mingma2 * tmp2);
                                                    if (k2 == in_) {
                                                        gap2 = work[((indgap + k2) - 1)];
                                                    } else if (k2 == 1) {
                                                        gap2 = work[(indgap + k2)];
                                                    } else {
                                                        gap2 = fmin(
                                                            work[((indgap + k2) - 1)],
                                                            work[(indgap + k2)],
                                                        );
                                                    }
                                                    iter2 = (iter2 + 1);
                                                    done2 = true;
                                                    if ((resid2 > (tol * gap2))
                                                        && ((rqcorr2).abs()
                                                            > ((lit(4.0) * eps) * (lambda2).abs())))
                                                    {
                                                        work[k2] = (lambda2 + rqcorr2);
                                                        if (iter2 < 8) {
                                                            done2 = false;
                                                        }
                                                    }
                                                }
                                                if (!(done1) || !(done2)) {
                                                    continue 'l142;
                                                }
                                                break 'l142;
                                            }
                                            iwork[ktot] = 1;
                                            ndone = (ndone + 1);
                                            zfrom = isuppz[((2 * ktot) - 1)];
                                            zto = isuppz[(2 * ktot)];
                                            {
                                                let w2_n = (1
                                                    + ((((zto - zfrom) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((zto - zfrom) + 1), nrminv, &mut w2_, 1);
                                                vput_(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            iwork[ktot2] = 1;
                                            ndone = (ndone + 1);
                                            zfrom = isuppz[((2 * ktot2) - 1)];
                                            zto = isuppz[(2 * ktot2)];
                                            {
                                                let w2_n = (1
                                                    + ((((zto - zfrom) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot2 - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((zto - zfrom) + 1), nrminv2, &mut w2_, 1);
                                                vput_(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot2 - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            k = (k + 2);
                                        } else {
                                            iter = 0;
                                            'l143: loop {
                                                lambda = work[k];
                                                {
                                                    let w2_ = vwin(
                                                        d,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            d.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w4_ = vwin(
                                                        l,
                                                        (ibegin - 1),
                                                        i32::min(
                                                            l.len() as i32 - (ibegin - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w6_ = vwin(
                                                        work,
                                                        ((indld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w8_ = vwin(
                                                        work,
                                                        ((indlld + 1) - 1),
                                                        i32::min(
                                                            work.len() as i32 - ((indlld + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w10_ = vwin(
                                                        gersch,
                                                        (((2 * oldien) + 1) - 1),
                                                        i32::min(
                                                            gersch.len() as i32
                                                                - (((2 * oldien) + 1) - 1),
                                                            cap_,
                                                        ),
                                                    );
                                                    let w12_n = (i32::min(
                                                        z.len() as i32
                                                            - (ibegin - 1
                                                                + (ktot - 1)
                                                                    * (z.get_shape()[0] as i32)),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w12_ = vwin(
                                                        z,
                                                        (ibegin - 1
                                                            + (ktot - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                    );
                                                    let w12_o = w12_.clone();
                                                    let mut t13_ = iwork[(iindr + ktot)];
                                                    let w15_n = (i32::min(
                                                        isuppz.len() as i32
                                                            - (((2 * ktot) - 1) - 1),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w15_ =
                                                        vwin(isuppz, (((2 * ktot) - 1) - 1), w15_n);
                                                    let w15_o = w15_.clone();
                                                    let w17_n = (i32::min(
                                                        work.len() as i32 - (indwrk - 1),
                                                        cap_,
                                                    ))
                                                    .max(1);
                                                    let mut w17_ = vwin(work, (indwrk - 1), w17_n);
                                                    let w17_o = w17_.clone();
                                                    dlar1v_tgk(
                                                        rep,
                                                        in_,
                                                        1,
                                                        in_,
                                                        lambda,
                                                        &w2_,
                                                        &w4_,
                                                        &w6_,
                                                        &w8_,
                                                        w[((wbegin + k) - 1)],
                                                        &w10_,
                                                        &mut w12_,
                                                        &mut ztz,
                                                        &mut mingma,
                                                        &mut t13_,
                                                        &mut w15_,
                                                        &mut w17_,
                                                    )?;
                                                    vput_(
                                                        z,
                                                        (ibegin - 1
                                                            + (ktot - 1)
                                                                * (z.get_shape()[0] as i32)),
                                                        w12_n,
                                                        &w12_,
                                                        &w12_o,
                                                    );
                                                    iwork[(iindr + ktot)] = t13_;
                                                    vput_(
                                                        isuppz,
                                                        (((2 * ktot) - 1) - 1),
                                                        w15_n,
                                                        &w15_,
                                                        &w15_o,
                                                    );
                                                    vput_(work, (indwrk - 1), w17_n, &w17_, &w17_o);
                                                }
                                                tmp = (one / ztz);
                                                nrminv = (tmp).sqrt();
                                                resid = ((mingma).abs() * nrminv);
                                                rqcorr = (mingma * tmp);
                                                if (k == in_) {
                                                    gap = work[((indgap + k) - 1)];
                                                } else if (k == 1) {
                                                    gap = work[(indgap + k)];
                                                } else {
                                                    gap = fmin(
                                                        work[((indgap + k) - 1)],
                                                        work[(indgap + k)],
                                                    );
                                                }
                                                iter = (iter + 1);
                                                if ((resid > (tol * gap))
                                                    && ((rqcorr).abs()
                                                        > ((lit(4.0) * eps) * (lambda).abs())))
                                                {
                                                    work[k] = (lambda + rqcorr);
                                                    if (iter < 8) {
                                                        continue 'l143;
                                                    }
                                                }
                                                break 'l143;
                                            }
                                            iwork[ktot] = 1;
                                            ndone = (ndone + 1);
                                            zfrom = isuppz[((2 * ktot) - 1)];
                                            zto = isuppz[(2 * ktot)];
                                            {
                                                let w2_n = (1
                                                    + ((((zto - zfrom) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((zto - zfrom) + 1), nrminv, &mut w2_, 1);
                                                vput_(
                                                    z,
                                                    (((ibegin + zfrom) - 1) - 1
                                                        + (ktot - 1) * (z.get_shape()[0] as i32)),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((zto - zfrom) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            k = (k + 1);
                                        }
                                        continue 'l141;
                                    }
                                    break 'l141;
                                }

                                i += st_;
                            }
                        }
                        ndepth = (ndepth + 1);
                        continue 'l40;
                    }
                    break 'l40;
                }
                j = (2 * wbegin);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (wbegin, wend, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        isuppz[(j - 1)] = (isuppz[(j - 1)] + oldien);
                        isuppz[j] = (isuppz[j] + oldien);
                        j = (j + 2);

                        i += st_;
                    }
                }
                ibegin = (iend + 1);
                wbegin = (wend + 1);
            }

            jblk += st_;
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Single Precision implementation of `sbsort`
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
pub fn sbsort(
    n: i32,
    mut s: &mut Fa<f32>,
    mut u: &mut Fa<f32>,
    ldu: i32,
    mut vt: &mut Fa<f32>,
    ldvt: i32,
    wantz: bool,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut p: f32 = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            k = i;
            p = s[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (s[j] < p) {
                        k = j;
                        p = s[j];
                    }

                    j += st_;
                }
            }
            if (k != i) {
                s[k] = s[i];
                s[i] = p;
                if wantz {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            u,
                            (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            u,
                            (1 - 1 + (k - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        sswap(n, &mut w2_, 1, &mut w4_, 1);
                        vput_(
                            u,
                            (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            u,
                            (1 - 1 + (k - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                        let mut w2_ =
                            swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                        let mut w4_ =
                            swin(vt, (k - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                        let w4_o = w4_.clone();
                        sswap(n, &mut w2_, i32::signum(ldvt), &mut w4_, i32::signum(ldvt));
                        sput_(
                            vt,
                            (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                            n,
                            ldvt,
                            &w2_,
                            &w2_o,
                        );
                        sput_(
                            vt,
                            (k - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                            n,
                            ldvt,
                            &w4_,
                            &w4_o,
                        );
                    }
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

/// Real Double Precision implementation of `dbsort`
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
pub fn dbsort(
    n: i32,
    mut s: &mut Fa<f64>,
    mut u: &mut Fa<f64>,
    ldu: i32,
    mut vt: &mut Fa<f64>,
    ldvt: i32,
    wantz: bool,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut p: f64 = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            k = i;
            p = s[i];
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (s[j] < p) {
                        k = j;
                        p = s[j];
                    }

                    j += st_;
                }
            }
            if (k != i) {
                s[k] = s[i];
                s[i] = p;
                if wantz {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            u,
                            (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            u,
                            (1 - 1 + (k - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        dswap(n, &mut w2_, 1, &mut w4_, 1);
                        vput_(
                            u,
                            (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            u,
                            (1 - 1 + (k - 1) * (u.get_shape()[0] as i32)),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                        let mut w2_ =
                            swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                        let mut w4_ =
                            swin(vt, (k - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                        let w4_o = w4_.clone();
                        dswap(n, &mut w2_, i32::signum(ldvt), &mut w4_, i32::signum(ldvt));
                        sput_(
                            vt,
                            (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                            n,
                            ldvt,
                            &w2_,
                            &w2_o,
                        );
                        sput_(
                            vt,
                            (k - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                            n,
                            ldvt,
                            &w4_,
                            &w4_o,
                        );
                    }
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

/// Real Single Precision implementation of `sbdsvdmr3_work`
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
pub fn sbdsvdmr3_work_work_size(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ldu: i32,
    ldvt: i32,
) -> Result<(f32, i32)> {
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
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut m: i32 = 0;
    let mut diagb: bool = false;
    let mut wantz: bool = false;
    let mut lquery: bool = false;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut idbl: i32 = 0;
    let mut iebl: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut indbl: i32 = 0;
    let mut inde2: i32 = 0;
    let mut indgsc: i32 = 0;
    let mut indisp: i32 = 0;
    let mut indisup: i32 = 0;
    let mut indiwk: i32 = 0;
    let mut indixw: i32 = 0;
    let mut indtgk: i32 = 0;
    let mut indwk: i32 = 0;
    let mut iq: i32 = 0;
    let mut j: i32 = 0;
    let mut jblk: i32 = 0;
    let mut k: i32 = 0;
    let mut kb: i32 = 0;
    let mut kzu: i32 = 0;
    let mut kzv: i32 = 0;
    let mut l: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut mpos: i32 = 0;
    let mut npos: i32 = 0;
    let mut nsplit: i32 = 0;
    let mut nzsv: i32 = 0;
    let mut tbeg: i32 = 0;
    let mut tend: i32 = 0;
    let mut bdim: i32 = 0;
    let mut bnrm: f32 = zero;
    let mut eps: f32 = zero;
    let mut rt2: f32 = zero;
    let mut scl: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut thresh: f32 = zero;
    let mut tol: f32 = zero;
    let mut znrm: f32 = zero;
    let mut ze: f32 = zero;
    let mut zg: f32 = zero;
    lwork = -1;
    liwork = -1;
    wantz = (jobz == EigJob::Vectors);
    upper = (uplo == Uplo::Upper);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    lwmin = imax(1, (((2 * n) * n) + (34 * n)));
    liwmin = imax(1, (24 * n));
    info = 0;
    if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(1);
    } else if !(upper || (uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if ((ldu < 1) || (wantz && (ldu < n))) {
        info = -(8);
    } else if ((ldvt < 1) || (wantz && (ldvt < n))) {
        info = -(10);
    } else if ((lwork < lwmin) && !(lquery)) {
        info = -(13);
    } else if ((liwork < liwmin) && !(lquery)) {
        info = -(15);
    }
    if (info == 0) {
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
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
    m = 0;
    if (n == 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if (n == 1) {
        m = 1;
        s[1_i32] = (d[1_i32]).abs();
        if wantz {
            u[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            vt[(1_i32, 1_i32)] = one;
        }
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    diagb = true;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (e[i] != zero) {
                diagb = false;
            }

            i += st_;
        }
    }
    if diagb {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = (d[i]).abs();

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            u[(i, j)] = zero;
                            vt[(i, j)] = zero;

                            i += st_;
                        }
                    }
                    u[(j, j)] = fsign(one, d[j]);
                    vt[(j, j)] = one;

                    j += st_;
                }
            }
        }
        {
            sbsort(n, s, u, ldu, vt, ldvt, wantz)?;
        }
        m = n;
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    eps = slamch(MachineParam::Precision);
    sfmin = slamch(MachineParam::SafeMin);
    rt2 = (lit(2.0)).sqrt();
    indtgk = 1;
    inde2 = (indtgk + (2 * n));
    indgsc = (inde2 + (2 * n));
    indwk = (indgsc + (4 * n));
    indisp = 1;
    indbl = (indisp + (2 * n));
    indixw = (indbl + (2 * n));
    indisup = (indixw + (2 * n));
    indiwk = (indisup + (2 * n));
    bnrm = {
        let r_ = slanst(Norm::Max, n, d, e);
        r_
    };
    scl = one;
    if ((bnrm > zero) && (bnrm < (sfmin).sqrt())) {
        scl = ((sfmin).sqrt() / bnrm);
    } else if (bnrm > (one / (sfmin).sqrt())) {
        scl = ((one / (sfmin).sqrt()) / bnrm);
    }
    if (scl != one) {
        {
            sscal(n, scl, d, 1);
        }
        {
            sscal((n - 1), scl, e, 1);
        }
        bnrm = (bnrm * scl);
    }
    {
        let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
        let mut w2_ = vwin(work, (indtgk - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
        let mut w4_ = vwin(work, (inde2 - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = (work.len() as i32 - (indgsc - 1)).max(1);
        let mut w6_ = vwin(work, (indgsc - 1), w6_n);
        let w6_o = w6_.clone();
        sbdtgk(uplo, n, d, e, &mut w2_, &mut w4_, &mut w6_)?;
        vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
        vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
        vput_(work, (indgsc - 1), w6_n, &w6_, &w6_o);
    }
    thresh = (eps * bnrm);
    nsplit = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((2 * n) - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((work[((inde2 + i) - 1)]).abs() <= thresh) {
                work[((inde2 + i) - 1)] = zero;
                nsplit = (nsplit + 1);
                iwork[((indisp + nsplit) - 1)] = i;
            }

            i += st_;
        }
    }
    nsplit = (nsplit + 1);
    iwork[((indisp + nsplit) - 1)] = (2 * n);
    idbl = indwk;
    iebl = ((indwk + n) + 1);
    iq = ((indwk + (2 * n)) + 2);
    mpos = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            npos = (bdim / 2);
            kb = npos;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    work[((idbl + l) - 1)] = (work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]).abs();

                    l += st_;
                }
            }
            if ((bdim % 2) == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb))));
                    let w6_o = w6_.clone();
                    let r_ = slasq1(kb, &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb))),
                        &w6_,
                        &w6_o,
                    );
                }
            } else {
                work[(idbl + kb)] = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb + 1).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb + 1))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb + 1).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb + 1))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb + 1))));
                    let w6_o = w6_.clone();
                    let r_ = slasq1((kb + 1), &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if (iinfo != 0) {
                info = 1;
                {
                    return Ok((work[1_i32], iwork[1_i32]));
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npos, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    s[(mpos + i)] = work[((idbl + npos) - i)];
                    iwork[(((indbl + mpos) + i) - 1)] = jblk;
                    iwork[(((indixw + mpos) + i) - 1)] = ((bdim - npos) + i);

                    i += st_;
                }
            }
            mpos = (mpos + npos);
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    nzsv = (n - mpos);
    if !(wantz) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[(mpos + i)] = zero;

                i += st_;
            }
        }
        {
            sbsort(n, s, u, ldu, vt, ldvt, false)?;
        }
        if (scl != one) {
            {
                sscal(n, (one / scl), s, 1);
            }
        }
        m = n;
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    kzu = 0;
    kzv = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            if ((bdim % 2) == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[((indwk + i) - 1)] = zero;

                        i += st_;
                    }
                }
                work[((indwk + tbeg) - 1)] = one;
                znrm = one;
                zg = one;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((bdim - 1) / 2), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        ze = -((work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]
                            / work[(((inde2 + tbeg) - 2) + (2 * l))])
                            * zg);
                        work[(((indwk + tbeg) - 1) + (2 * l))] = ze;
                        znrm = (znrm + (ze * ze));
                        zg = ze;

                        l += st_;
                    }
                }
                znrm = (znrm).sqrt();
                if ((tbeg % 2) == 1) {
                    if upper {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    }
                } else {
                    if upper {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    }
                }
            }
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    if (mpos > 0) {
        tol = fmax((fr((2 * n)) * eps), zero);
        {
            let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
            let mut w2_ = vwin(work, (indtgk - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
            let mut w4_ = vwin(work, (inde2 - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_ = vwin(iwork, (indisp - 1), iwork.len() as i32 - (indisp - 1));
            let w8_ = vwin(iwork, (indbl - 1), iwork.len() as i32 - (indbl - 1));
            let w10_ = vwin(iwork, (indixw - 1), iwork.len() as i32 - (indixw - 1));
            let w12_ = vwin(work, (indgsc - 1), work.len() as i32 - (indgsc - 1));
            let (w14_ld, w14_c) = (
                (2 * n).max(1),
                (((work.len() as i32 - (indwk - 1)).max(1) + (2 * n).max(1) - 1) / (2 * n).max(1))
                    .max(1),
            );
            let mut w14_ = mwin(work, (indwk - 1), w14_ld, w14_c);
            let w14_o = w14_.clone();
            let w16_n = (iwork.len() as i32 - (indisup - 1)).max(1);
            let mut w16_ = vwin(iwork, (indisup - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = (work.len() as i32 - ((indwk + ((2 * n) * mpos)) - 1)).max(1);
            let mut w18_ = vwin(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (iwork.len() as i32 - (indiwk - 1)).max(1);
            let mut w20_ = vwin(iwork, (indiwk - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = slarrv_tgk(
                (2 * n),
                &mut w2_,
                &mut w4_,
                &w6_,
                mpos,
                s,
                &w8_,
                &w10_,
                &w12_,
                tol,
                &mut w14_,
                (2 * n),
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            iinfo = t_;
            vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
            vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
            mput_(work, (indwk - 1), w14_ld, w14_c, &w14_, &w14_o);
            vput_(iwork, (indisup - 1), w16_n, &w16_, &w16_o);
            vput_(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n, &w18_, &w18_o);
            vput_(iwork, (indiwk - 1), w20_n, &w20_, &w20_o);
        }
        if (iinfo != 0) {
            info = 2;
            {
                return Ok((work[1_i32], iwork[1_i32]));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mpos, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if upper {
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        } else {
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        }

                        i += st_;
                    }
                }

                k += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            s[(mpos + i)] = zero;

            i += st_;
        }
    }
    m = n;
    {
        sbsort(n, s, u, ldu, vt, ldvt, true)?;
    }
    if (scl != one) {
        {
            sscal(n, (one / scl), s, 1);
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

/// Real Single Precision implementation of `sbdsvdmr3_work`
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
pub fn sbdsvdmr3_work(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    mut d: &mut Fa<f32>,
    mut e: &mut Fa<f32>,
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
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut m: i32 = 0;
    let mut diagb: bool = false;
    let mut wantz: bool = false;
    let mut lquery: bool = false;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut idbl: i32 = 0;
    let mut iebl: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut indbl: i32 = 0;
    let mut inde2: i32 = 0;
    let mut indgsc: i32 = 0;
    let mut indisp: i32 = 0;
    let mut indisup: i32 = 0;
    let mut indiwk: i32 = 0;
    let mut indixw: i32 = 0;
    let mut indtgk: i32 = 0;
    let mut indwk: i32 = 0;
    let mut iq: i32 = 0;
    let mut j: i32 = 0;
    let mut jblk: i32 = 0;
    let mut k: i32 = 0;
    let mut kb: i32 = 0;
    let mut kzu: i32 = 0;
    let mut kzv: i32 = 0;
    let mut l: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut mpos: i32 = 0;
    let mut npos: i32 = 0;
    let mut nsplit: i32 = 0;
    let mut nzsv: i32 = 0;
    let mut tbeg: i32 = 0;
    let mut tend: i32 = 0;
    let mut bdim: i32 = 0;
    let mut bnrm: f32 = zero;
    let mut eps: f32 = zero;
    let mut rt2: f32 = zero;
    let mut scl: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut thresh: f32 = zero;
    let mut tol: f32 = zero;
    let mut znrm: f32 = zero;
    let mut ze: f32 = zero;
    let mut zg: f32 = zero;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wantz = (jobz == EigJob::Vectors);
    upper = (uplo == Uplo::Upper);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    lwmin = imax(1, (((2 * n) * n) + (34 * n)));
    liwmin = imax(1, (24 * n));
    info = 0;
    if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(1);
    } else if !(upper || (uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if ((ldu < 1) || (wantz && (ldu < n))) {
        info = -(8);
    } else if ((ldvt < 1) || (wantz && (ldvt < n))) {
        info = -(10);
    } else if ((lwork < lwmin) && !(lquery)) {
        info = -(13);
    } else if ((liwork < liwmin) && !(lquery)) {
        info = -(15);
    }
    if (info == 0) {
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((m, info));
        }
    } else if lquery {
        {
            return Ok((m, info));
        }
    }
    m = 0;
    if (n == 0) {
        {
            return Ok((m, info));
        }
    }
    if (n == 1) {
        m = 1;
        s[1_i32] = (d[1_i32]).abs();
        if wantz {
            u[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            vt[(1_i32, 1_i32)] = one;
        }
        {
            return Ok((m, info));
        }
    }
    diagb = true;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (e[i] != zero) {
                diagb = false;
            }

            i += st_;
        }
    }
    if diagb {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = (d[i]).abs();

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            u[(i, j)] = zero;
                            vt[(i, j)] = zero;

                            i += st_;
                        }
                    }
                    u[(j, j)] = fsign(one, d[j]);
                    vt[(j, j)] = one;

                    j += st_;
                }
            }
        }
        {
            sbsort(n, s, u, ldu, vt, ldvt, wantz)?;
        }
        m = n;
        {
            return Ok((m, info));
        }
    }
    eps = slamch(MachineParam::Precision);
    sfmin = slamch(MachineParam::SafeMin);
    rt2 = (lit(2.0)).sqrt();
    indtgk = 1;
    inde2 = (indtgk + (2 * n));
    indgsc = (inde2 + (2 * n));
    indwk = (indgsc + (4 * n));
    indisp = 1;
    indbl = (indisp + (2 * n));
    indixw = (indbl + (2 * n));
    indisup = (indixw + (2 * n));
    indiwk = (indisup + (2 * n));
    bnrm = {
        let r_ = slanst(Norm::Max, n, d, e);
        r_
    };
    scl = one;
    if ((bnrm > zero) && (bnrm < (sfmin).sqrt())) {
        scl = ((sfmin).sqrt() / bnrm);
    } else if (bnrm > (one / (sfmin).sqrt())) {
        scl = ((one / (sfmin).sqrt()) / bnrm);
    }
    if (scl != one) {
        {
            sscal(n, scl, d, 1);
        }
        {
            sscal((n - 1), scl, e, 1);
        }
        bnrm = (bnrm * scl);
    }
    {
        let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
        let mut w2_ = vwin(work, (indtgk - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
        let mut w4_ = vwin(work, (inde2 - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = (work.len() as i32 - (indgsc - 1)).max(1);
        let mut w6_ = vwin(work, (indgsc - 1), w6_n);
        let w6_o = w6_.clone();
        sbdtgk(uplo, n, d, e, &mut w2_, &mut w4_, &mut w6_)?;
        vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
        vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
        vput_(work, (indgsc - 1), w6_n, &w6_, &w6_o);
    }
    thresh = (eps * bnrm);
    nsplit = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((2 * n) - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((work[((inde2 + i) - 1)]).abs() <= thresh) {
                work[((inde2 + i) - 1)] = zero;
                nsplit = (nsplit + 1);
                iwork[((indisp + nsplit) - 1)] = i;
            }

            i += st_;
        }
    }
    nsplit = (nsplit + 1);
    iwork[((indisp + nsplit) - 1)] = (2 * n);
    idbl = indwk;
    iebl = ((indwk + n) + 1);
    iq = ((indwk + (2 * n)) + 2);
    mpos = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            npos = (bdim / 2);
            kb = npos;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    work[((idbl + l) - 1)] = (work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]).abs();

                    l += st_;
                }
            }
            if ((bdim % 2) == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb))));
                    let w6_o = w6_.clone();
                    let r_ = slasq1(kb, &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb))),
                        &w6_,
                        &w6_o,
                    );
                }
            } else {
                work[(idbl + kb)] = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb + 1).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb + 1))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb + 1).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb + 1))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb + 1))));
                    let w6_o = w6_.clone();
                    let r_ = slasq1((kb + 1), &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if (iinfo != 0) {
                info = 1;
                {
                    return Ok((m, info));
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npos, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    s[(mpos + i)] = work[((idbl + npos) - i)];
                    iwork[(((indbl + mpos) + i) - 1)] = jblk;
                    iwork[(((indixw + mpos) + i) - 1)] = ((bdim - npos) + i);

                    i += st_;
                }
            }
            mpos = (mpos + npos);
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    nzsv = (n - mpos);
    if !(wantz) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[(mpos + i)] = zero;

                i += st_;
            }
        }
        {
            sbsort(n, s, u, ldu, vt, ldvt, false)?;
        }
        if (scl != one) {
            {
                sscal(n, (one / scl), s, 1);
            }
        }
        m = n;
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
        {
            return Ok((m, info));
        }
    }
    kzu = 0;
    kzv = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            if ((bdim % 2) == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[((indwk + i) - 1)] = zero;

                        i += st_;
                    }
                }
                work[((indwk + tbeg) - 1)] = one;
                znrm = one;
                zg = one;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((bdim - 1) / 2), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        ze = -((work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]
                            / work[(((inde2 + tbeg) - 2) + (2 * l))])
                            * zg);
                        work[(((indwk + tbeg) - 1) + (2 * l))] = ze;
                        znrm = (znrm + (ze * ze));
                        zg = ze;

                        l += st_;
                    }
                }
                znrm = (znrm).sqrt();
                if ((tbeg % 2) == 1) {
                    if upper {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    }
                } else {
                    if upper {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    }
                }
            }
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    if (mpos > 0) {
        tol = fmax((fr((2 * n)) * eps), zero);
        {
            let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
            let mut w2_ = vwin(work, (indtgk - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
            let mut w4_ = vwin(work, (inde2 - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_ = vwin(iwork, (indisp - 1), iwork.len() as i32 - (indisp - 1));
            let w8_ = vwin(iwork, (indbl - 1), iwork.len() as i32 - (indbl - 1));
            let w10_ = vwin(iwork, (indixw - 1), iwork.len() as i32 - (indixw - 1));
            let w12_ = vwin(work, (indgsc - 1), work.len() as i32 - (indgsc - 1));
            let (w14_ld, w14_c) = (
                (2 * n).max(1),
                (((work.len() as i32 - (indwk - 1)).max(1) + (2 * n).max(1) - 1) / (2 * n).max(1))
                    .max(1),
            );
            let mut w14_ = mwin(work, (indwk - 1), w14_ld, w14_c);
            let w14_o = w14_.clone();
            let w16_n = (iwork.len() as i32 - (indisup - 1)).max(1);
            let mut w16_ = vwin(iwork, (indisup - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = (work.len() as i32 - ((indwk + ((2 * n) * mpos)) - 1)).max(1);
            let mut w18_ = vwin(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (iwork.len() as i32 - (indiwk - 1)).max(1);
            let mut w20_ = vwin(iwork, (indiwk - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = slarrv_tgk(
                (2 * n),
                &mut w2_,
                &mut w4_,
                &w6_,
                mpos,
                s,
                &w8_,
                &w10_,
                &w12_,
                tol,
                &mut w14_,
                (2 * n),
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            iinfo = t_;
            vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
            vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
            mput_(work, (indwk - 1), w14_ld, w14_c, &w14_, &w14_o);
            vput_(iwork, (indisup - 1), w16_n, &w16_, &w16_o);
            vput_(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n, &w18_, &w18_o);
            vput_(iwork, (indiwk - 1), w20_n, &w20_, &w20_o);
        }
        if (iinfo != 0) {
            info = 2;
            {
                return Ok((m, info));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mpos, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if upper {
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        } else {
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        }

                        i += st_;
                    }
                }

                k += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            s[(mpos + i)] = zero;

            i += st_;
        }
    }
    m = n;
    {
        sbsort(n, s, u, ldu, vt, ldvt, true)?;
    }
    if (scl != one) {
        {
            sscal(n, (one / scl), s, 1);
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwmin);
        r_
    };
    iwork[1_i32] = liwmin;
    {
        return Ok((m, info));
    }

    Ok((m, info))
}

/// Real Double Precision implementation of `dbdsvdmr3_work`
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
pub fn dbdsvdmr3_work_work_size(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ldu: i32,
    ldvt: i32,
) -> Result<(f64, i32)> {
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
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut m: i32 = 0;
    let mut diagb: bool = false;
    let mut wantz: bool = false;
    let mut lquery: bool = false;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut idbl: i32 = 0;
    let mut iebl: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut indbl: i32 = 0;
    let mut inde2: i32 = 0;
    let mut indgsc: i32 = 0;
    let mut indisp: i32 = 0;
    let mut indisup: i32 = 0;
    let mut indiwk: i32 = 0;
    let mut indixw: i32 = 0;
    let mut indtgk: i32 = 0;
    let mut indwk: i32 = 0;
    let mut iq: i32 = 0;
    let mut j: i32 = 0;
    let mut jblk: i32 = 0;
    let mut k: i32 = 0;
    let mut kb: i32 = 0;
    let mut kzu: i32 = 0;
    let mut kzv: i32 = 0;
    let mut l: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut mpos: i32 = 0;
    let mut npos: i32 = 0;
    let mut nsplit: i32 = 0;
    let mut nzsv: i32 = 0;
    let mut tbeg: i32 = 0;
    let mut tend: i32 = 0;
    let mut bdim: i32 = 0;
    let mut bnrm: f64 = zero;
    let mut eps: f64 = zero;
    let mut rt2: f64 = zero;
    let mut scl: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut thresh: f64 = zero;
    let mut tol: f64 = zero;
    let mut znrm: f64 = zero;
    let mut ze: f64 = zero;
    let mut zg: f64 = zero;
    lwork = -1;
    liwork = -1;
    wantz = (jobz == EigJob::Vectors);
    upper = (uplo == Uplo::Upper);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    lwmin = imax(1, (((2 * n) * n) + (34 * n)));
    liwmin = imax(1, (24 * n));
    info = 0;
    if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(1);
    } else if !(upper || (uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if ((ldu < 1) || (wantz && (ldu < n))) {
        info = -(8);
    } else if ((ldvt < 1) || (wantz && (ldvt < n))) {
        info = -(10);
    } else if ((lwork < lwmin) && !(lquery)) {
        info = -(13);
    } else if ((liwork < liwmin) && !(lquery)) {
        info = -(15);
    }
    if (info == 0) {
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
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
    m = 0;
    if (n == 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if (n == 1) {
        m = 1;
        s[1_i32] = (d[1_i32]).abs();
        if wantz {
            u[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            vt[(1_i32, 1_i32)] = one;
        }
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    diagb = true;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (e[i] != zero) {
                diagb = false;
            }

            i += st_;
        }
    }
    if diagb {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = (d[i]).abs();

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            u[(i, j)] = zero;
                            vt[(i, j)] = zero;

                            i += st_;
                        }
                    }
                    u[(j, j)] = fsign(one, d[j]);
                    vt[(j, j)] = one;

                    j += st_;
                }
            }
        }
        {
            dbsort(n, s, u, ldu, vt, ldvt, wantz)?;
        }
        m = n;
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    eps = dlamch(MachineParam::Precision);
    sfmin = dlamch(MachineParam::SafeMin);
    rt2 = (lit(2.0)).sqrt();
    indtgk = 1;
    inde2 = (indtgk + (2 * n));
    indgsc = (inde2 + (2 * n));
    indwk = (indgsc + (4 * n));
    indisp = 1;
    indbl = (indisp + (2 * n));
    indixw = (indbl + (2 * n));
    indisup = (indixw + (2 * n));
    indiwk = (indisup + (2 * n));
    bnrm = {
        let r_ = dlanst(Norm::Max, n, d, e);
        r_
    };
    scl = one;
    if ((bnrm > zero) && (bnrm < (sfmin).sqrt())) {
        scl = ((sfmin).sqrt() / bnrm);
    } else if (bnrm > (one / (sfmin).sqrt())) {
        scl = ((one / (sfmin).sqrt()) / bnrm);
    }
    if (scl != one) {
        {
            dscal(n, scl, d, 1);
        }
        {
            dscal((n - 1), scl, e, 1);
        }
        bnrm = (bnrm * scl);
    }
    {
        let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
        let mut w2_ = vwin(work, (indtgk - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
        let mut w4_ = vwin(work, (inde2 - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = (work.len() as i32 - (indgsc - 1)).max(1);
        let mut w6_ = vwin(work, (indgsc - 1), w6_n);
        let w6_o = w6_.clone();
        dbdtgk(uplo, n, d, e, &mut w2_, &mut w4_, &mut w6_)?;
        vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
        vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
        vput_(work, (indgsc - 1), w6_n, &w6_, &w6_o);
    }
    thresh = (eps * bnrm);
    nsplit = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((2 * n) - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((work[((inde2 + i) - 1)]).abs() <= thresh) {
                work[((inde2 + i) - 1)] = zero;
                nsplit = (nsplit + 1);
                iwork[((indisp + nsplit) - 1)] = i;
            }

            i += st_;
        }
    }
    nsplit = (nsplit + 1);
    iwork[((indisp + nsplit) - 1)] = (2 * n);
    idbl = indwk;
    iebl = ((indwk + n) + 1);
    iq = ((indwk + (2 * n)) + 2);
    mpos = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            npos = (bdim / 2);
            kb = npos;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    work[((idbl + l) - 1)] = (work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]).abs();

                    l += st_;
                }
            }
            if ((bdim % 2) == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb))));
                    let w6_o = w6_.clone();
                    let r_ = dlasq1(kb, &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb))),
                        &w6_,
                        &w6_o,
                    );
                }
            } else {
                work[(idbl + kb)] = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb + 1).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb + 1))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb + 1).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb + 1))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb + 1))));
                    let w6_o = w6_.clone();
                    let r_ = dlasq1((kb + 1), &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if (iinfo != 0) {
                info = 1;
                {
                    return Ok((work[1_i32], iwork[1_i32]));
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npos, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    s[(mpos + i)] = work[((idbl + npos) - i)];
                    iwork[(((indbl + mpos) + i) - 1)] = jblk;
                    iwork[(((indixw + mpos) + i) - 1)] = ((bdim - npos) + i);

                    i += st_;
                }
            }
            mpos = (mpos + npos);
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    nzsv = (n - mpos);
    if !(wantz) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[(mpos + i)] = zero;

                i += st_;
            }
        }
        {
            dbsort(n, s, u, ldu, vt, ldvt, false)?;
        }
        if (scl != one) {
            {
                dscal(n, (one / scl), s, 1);
            }
        }
        m = n;
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    kzu = 0;
    kzv = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            if ((bdim % 2) == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[((indwk + i) - 1)] = zero;

                        i += st_;
                    }
                }
                work[((indwk + tbeg) - 1)] = one;
                znrm = one;
                zg = one;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((bdim - 1) / 2), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        ze = -((work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]
                            / work[(((inde2 + tbeg) - 2) + (2 * l))])
                            * zg);
                        work[(((indwk + tbeg) - 1) + (2 * l))] = ze;
                        znrm = (znrm + (ze * ze));
                        zg = ze;

                        l += st_;
                    }
                }
                znrm = (znrm).sqrt();
                if ((tbeg % 2) == 1) {
                    if upper {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    }
                } else {
                    if upper {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    }
                }
            }
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    if (mpos > 0) {
        tol = fmax((fr((2 * n)) * eps), zero);
        {
            let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
            let mut w2_ = vwin(work, (indtgk - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
            let mut w4_ = vwin(work, (inde2 - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_ = vwin(iwork, (indisp - 1), iwork.len() as i32 - (indisp - 1));
            let w8_ = vwin(iwork, (indbl - 1), iwork.len() as i32 - (indbl - 1));
            let w10_ = vwin(iwork, (indixw - 1), iwork.len() as i32 - (indixw - 1));
            let w12_ = vwin(work, (indgsc - 1), work.len() as i32 - (indgsc - 1));
            let (w14_ld, w14_c) = (
                (2 * n).max(1),
                (((work.len() as i32 - (indwk - 1)).max(1) + (2 * n).max(1) - 1) / (2 * n).max(1))
                    .max(1),
            );
            let mut w14_ = mwin(work, (indwk - 1), w14_ld, w14_c);
            let w14_o = w14_.clone();
            let w16_n = (iwork.len() as i32 - (indisup - 1)).max(1);
            let mut w16_ = vwin(iwork, (indisup - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = (work.len() as i32 - ((indwk + ((2 * n) * mpos)) - 1)).max(1);
            let mut w18_ = vwin(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (iwork.len() as i32 - (indiwk - 1)).max(1);
            let mut w20_ = vwin(iwork, (indiwk - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = dlarrv_tgk(
                (2 * n),
                &mut w2_,
                &mut w4_,
                &w6_,
                mpos,
                s,
                &w8_,
                &w10_,
                &w12_,
                tol,
                &mut w14_,
                (2 * n),
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            iinfo = t_;
            vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
            vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
            mput_(work, (indwk - 1), w14_ld, w14_c, &w14_, &w14_o);
            vput_(iwork, (indisup - 1), w16_n, &w16_, &w16_o);
            vput_(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n, &w18_, &w18_o);
            vput_(iwork, (indiwk - 1), w20_n, &w20_, &w20_o);
        }
        if (iinfo != 0) {
            info = 2;
            {
                return Ok((work[1_i32], iwork[1_i32]));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mpos, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if upper {
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        } else {
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        }

                        i += st_;
                    }
                }

                k += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            s[(mpos + i)] = zero;

            i += st_;
        }
    }
    m = n;
    {
        dbsort(n, s, u, ldu, vt, ldvt, true)?;
    }
    if (scl != one) {
        {
            dscal(n, (one / scl), s, 1);
        }
    }
    work[1_i32] = fr(lwmin);
    iwork[1_i32] = liwmin;
    {
        return Ok((work[1_i32], iwork[1_i32]));
    }

    Ok((work[1_i32], iwork[1_i32]))
}

/// Real Double Precision implementation of `dbdsvdmr3_work`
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
pub fn dbdsvdmr3_work(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    mut d: &mut Fa<f64>,
    mut e: &mut Fa<f64>,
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
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut m: i32 = 0;
    let mut diagb: bool = false;
    let mut wantz: bool = false;
    let mut lquery: bool = false;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut idbl: i32 = 0;
    let mut iebl: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut indbl: i32 = 0;
    let mut inde2: i32 = 0;
    let mut indgsc: i32 = 0;
    let mut indisp: i32 = 0;
    let mut indisup: i32 = 0;
    let mut indiwk: i32 = 0;
    let mut indixw: i32 = 0;
    let mut indtgk: i32 = 0;
    let mut indwk: i32 = 0;
    let mut iq: i32 = 0;
    let mut j: i32 = 0;
    let mut jblk: i32 = 0;
    let mut k: i32 = 0;
    let mut kb: i32 = 0;
    let mut kzu: i32 = 0;
    let mut kzv: i32 = 0;
    let mut l: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut mpos: i32 = 0;
    let mut npos: i32 = 0;
    let mut nsplit: i32 = 0;
    let mut nzsv: i32 = 0;
    let mut tbeg: i32 = 0;
    let mut tend: i32 = 0;
    let mut bdim: i32 = 0;
    let mut bnrm: f64 = zero;
    let mut eps: f64 = zero;
    let mut rt2: f64 = zero;
    let mut scl: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut thresh: f64 = zero;
    let mut tol: f64 = zero;
    let mut znrm: f64 = zero;
    let mut ze: f64 = zero;
    let mut zg: f64 = zero;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wantz = (jobz == EigJob::Vectors);
    upper = (uplo == Uplo::Upper);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    lwmin = imax(1, (((2 * n) * n) + (34 * n)));
    liwmin = imax(1, (24 * n));
    info = 0;
    if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(1);
    } else if !(upper || (uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if ((ldu < 1) || (wantz && (ldu < n))) {
        info = -(8);
    } else if ((ldvt < 1) || (wantz && (ldvt < n))) {
        info = -(10);
    } else if ((lwork < lwmin) && !(lquery)) {
        info = -(13);
    } else if ((liwork < liwmin) && !(lquery)) {
        info = -(15);
    }
    if (info == 0) {
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((m, info));
        }
    } else if lquery {
        {
            return Ok((m, info));
        }
    }
    m = 0;
    if (n == 0) {
        {
            return Ok((m, info));
        }
    }
    if (n == 1) {
        m = 1;
        s[1_i32] = (d[1_i32]).abs();
        if wantz {
            u[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            vt[(1_i32, 1_i32)] = one;
        }
        {
            return Ok((m, info));
        }
    }
    diagb = true;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (n - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (e[i] != zero) {
                diagb = false;
            }

            i += st_;
        }
    }
    if diagb {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = (d[i]).abs();

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            u[(i, j)] = zero;
                            vt[(i, j)] = zero;

                            i += st_;
                        }
                    }
                    u[(j, j)] = fsign(one, d[j]);
                    vt[(j, j)] = one;

                    j += st_;
                }
            }
        }
        {
            dbsort(n, s, u, ldu, vt, ldvt, wantz)?;
        }
        m = n;
        {
            return Ok((m, info));
        }
    }
    eps = dlamch(MachineParam::Precision);
    sfmin = dlamch(MachineParam::SafeMin);
    rt2 = (lit(2.0)).sqrt();
    indtgk = 1;
    inde2 = (indtgk + (2 * n));
    indgsc = (inde2 + (2 * n));
    indwk = (indgsc + (4 * n));
    indisp = 1;
    indbl = (indisp + (2 * n));
    indixw = (indbl + (2 * n));
    indisup = (indixw + (2 * n));
    indiwk = (indisup + (2 * n));
    bnrm = {
        let r_ = dlanst(Norm::Max, n, d, e);
        r_
    };
    scl = one;
    if ((bnrm > zero) && (bnrm < (sfmin).sqrt())) {
        scl = ((sfmin).sqrt() / bnrm);
    } else if (bnrm > (one / (sfmin).sqrt())) {
        scl = ((one / (sfmin).sqrt()) / bnrm);
    }
    if (scl != one) {
        {
            dscal(n, scl, d, 1);
        }
        {
            dscal((n - 1), scl, e, 1);
        }
        bnrm = (bnrm * scl);
    }
    {
        let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
        let mut w2_ = vwin(work, (indtgk - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
        let mut w4_ = vwin(work, (inde2 - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = (work.len() as i32 - (indgsc - 1)).max(1);
        let mut w6_ = vwin(work, (indgsc - 1), w6_n);
        let w6_o = w6_.clone();
        dbdtgk(uplo, n, d, e, &mut w2_, &mut w4_, &mut w6_)?;
        vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
        vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
        vput_(work, (indgsc - 1), w6_n, &w6_, &w6_o);
    }
    thresh = (eps * bnrm);
    nsplit = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((2 * n) - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if ((work[((inde2 + i) - 1)]).abs() <= thresh) {
                work[((inde2 + i) - 1)] = zero;
                nsplit = (nsplit + 1);
                iwork[((indisp + nsplit) - 1)] = i;
            }

            i += st_;
        }
    }
    nsplit = (nsplit + 1);
    iwork[((indisp + nsplit) - 1)] = (2 * n);
    idbl = indwk;
    iebl = ((indwk + n) + 1);
    iq = ((indwk + (2 * n)) + 2);
    mpos = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            npos = (bdim / 2);
            kb = npos;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                l = lo_;
                while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                    work[((idbl + l) - 1)] = (work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]).abs();

                    l += st_;
                }
            }
            if ((bdim % 2) == 0) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (kb - 1), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb))));
                    let w6_o = w6_.clone();
                    let r_ = dlasq1(kb, &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb))),
                        &w6_,
                        &w6_o,
                    );
                }
            } else {
                work[(idbl + kb)] = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, kb, 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        work[((iebl + l) - 1)] = (work[(((inde2 + tbeg) - 2) + (2 * l))]).abs();

                        l += st_;
                    }
                }
                {
                    let w2_n = (kb + 1).max(1);
                    let mut w2_ = vwin(work, (idbl - 1), i32::min(w2_n, i32::max(1, (kb + 1))));
                    let w2_o = w2_.clone();
                    let w4_n = (kb + 1).max(1);
                    let mut w4_ = vwin(work, (iebl - 1), i32::min(w4_n, i32::max(1, (kb + 1))));
                    let w4_o = w4_.clone();
                    let w6_n = (work.len() as i32 - (iq - 1)).max(1);
                    let mut w6_ = vwin(work, (iq - 1), i32::min(w6_n, i32::max(1, 4 * (kb + 1))));
                    let w6_o = w6_.clone();
                    let r_ = dlasq1((kb + 1), &mut w2_, &mut w4_, &mut w6_)?;
                    iinfo = r_;
                    vput_(
                        work,
                        (idbl - 1),
                        i32::min(w2_n, i32::max(1, (kb + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (iebl - 1),
                        i32::min(w4_n, i32::max(1, (kb + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iq - 1),
                        i32::min(w6_n, i32::max(1, 4 * (kb + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if (iinfo != 0) {
                info = 1;
                {
                    return Ok((m, info));
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, npos, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    s[(mpos + i)] = work[((idbl + npos) - i)];
                    iwork[(((indbl + mpos) + i) - 1)] = jblk;
                    iwork[(((indixw + mpos) + i) - 1)] = ((bdim - npos) + i);

                    i += st_;
                }
            }
            mpos = (mpos + npos);
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    nzsv = (n - mpos);
    if !(wantz) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[(mpos + i)] = zero;

                i += st_;
            }
        }
        {
            dbsort(n, s, u, ldu, vt, ldvt, false)?;
        }
        if (scl != one) {
            {
                dscal(n, (one / scl), s, 1);
            }
        }
        m = n;
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
        {
            return Ok((m, info));
        }
    }
    kzu = 0;
    kzv = 0;
    tbeg = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nsplit, 1);
        jblk = lo_;
        while (st_ > 0 && jblk <= hi_) || (st_ < 0 && jblk >= hi_) {
            tend = iwork[((indisp + jblk) - 1)];
            bdim = ((tend - tbeg) + 1);
            if ((bdim % 2) == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, (2 * n), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[((indwk + i) - 1)] = zero;

                        i += st_;
                    }
                }
                work[((indwk + tbeg) - 1)] = one;
                znrm = one;
                zg = one;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ((bdim - 1) / 2), 1);
                    l = lo_;
                    while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
                        ze = -((work[((((inde2 + tbeg) - 2) + (2 * l)) - 1)]
                            / work[(((inde2 + tbeg) - 2) + (2 * l))])
                            * zg);
                        work[(((indwk + tbeg) - 1) + (2 * l))] = ze;
                        znrm = (znrm + (ze * ze));
                        zg = ze;

                        l += st_;
                    }
                }
                znrm = (znrm).sqrt();
                if ((tbeg % 2) == 1) {
                    if upper {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 2)] / znrm);

                                i += st_;
                            }
                        }
                    }
                } else {
                    if upper {
                        kzu = (kzu + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                u[(i, (mpos + kzu))] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    } else {
                        kzv = (kzv + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vt[((mpos + kzv), i)] = (work[((indwk + (2 * i)) - 1)] / znrm);

                                i += st_;
                            }
                        }
                    }
                }
            }
            tbeg = (tend + 1);

            jblk += st_;
        }
    }
    if (mpos > 0) {
        tol = fmax((fr((2 * n)) * eps), zero);
        {
            let w2_n = (work.len() as i32 - (indtgk - 1)).max(1);
            let mut w2_ = vwin(work, (indtgk - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (inde2 - 1)).max(1);
            let mut w4_ = vwin(work, (inde2 - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_ = vwin(iwork, (indisp - 1), iwork.len() as i32 - (indisp - 1));
            let w8_ = vwin(iwork, (indbl - 1), iwork.len() as i32 - (indbl - 1));
            let w10_ = vwin(iwork, (indixw - 1), iwork.len() as i32 - (indixw - 1));
            let w12_ = vwin(work, (indgsc - 1), work.len() as i32 - (indgsc - 1));
            let (w14_ld, w14_c) = (
                (2 * n).max(1),
                (((work.len() as i32 - (indwk - 1)).max(1) + (2 * n).max(1) - 1) / (2 * n).max(1))
                    .max(1),
            );
            let mut w14_ = mwin(work, (indwk - 1), w14_ld, w14_c);
            let w14_o = w14_.clone();
            let w16_n = (iwork.len() as i32 - (indisup - 1)).max(1);
            let mut w16_ = vwin(iwork, (indisup - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = (work.len() as i32 - ((indwk + ((2 * n) * mpos)) - 1)).max(1);
            let mut w18_ = vwin(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (iwork.len() as i32 - (indiwk - 1)).max(1);
            let mut w20_ = vwin(iwork, (indiwk - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = dlarrv_tgk(
                (2 * n),
                &mut w2_,
                &mut w4_,
                &w6_,
                mpos,
                s,
                &w8_,
                &w10_,
                &w12_,
                tol,
                &mut w14_,
                (2 * n),
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            iinfo = t_;
            vput_(work, (indtgk - 1), w2_n, &w2_, &w2_o);
            vput_(work, (inde2 - 1), w4_n, &w4_, &w4_o);
            mput_(work, (indwk - 1), w14_ld, w14_c, &w14_, &w14_o);
            vput_(iwork, (indisup - 1), w16_n, &w16_, &w16_o);
            vput_(work, ((indwk + ((2 * n) * mpos)) - 1), w18_n, &w18_, &w18_o);
            vput_(iwork, (indiwk - 1), w20_n, &w20_, &w20_o);
        }
        if (iinfo != 0) {
            info = 2;
            {
                return Ok((m, info));
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, mpos, 1);
            k = lo_;
            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        if upper {
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        } else {
                            u[(i, k)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 2))]);
                            vt[(k, i)] =
                                (rt2 * work[((indwk + (((k - 1) * 2) * n)) + ((2 * i) - 1))]);
                        }

                        i += st_;
                    }
                }

                k += st_;
            }
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nzsv, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            s[(mpos + i)] = zero;

            i += st_;
        }
    }
    m = n;
    {
        dbsort(n, s, u, ldu, vt, ldvt, true)?;
    }
    if (scl != one) {
        {
            dscal(n, (one / scl), s, 1);
        }
    }
    work[1_i32] = fr(lwmin);
    iwork[1_i32] = liwmin;
    {
        return Ok((m, info));
    }

    Ok((m, info))
}

/// Real Single Precision implementation of `sbdsvdmr3`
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
pub fn sbdsvdmr3_work_size(
    uplo: Uplo,
    jobz: EigJob,
    range: EigRange,
    n: i32,
    vl: f32,
    vu: f32,
    il: i32,
    iu: i32,
    ldz: i32,
) -> Result<(f32, i32)> {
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
    let mut s_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let s = &mut s_s;
    let mut z_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut allsv: bool = false;
    let mut badout: bool = false;
    let mut indsv: bool = false;
    let mut lower: bool = false;
    let mut lquery: bool = false;
    let mut valsv: bool = false;
    let mut wantz: bool = false;
    let mut compc: Compz = Compz::NoVectors;
    let mut i: i32 = 0;
    let mut idcopy: i32 = 0;
    let mut iecopy: i32 = 0;
    let mut isfull: i32 = 0;
    let mut iufull: i32 = 0;
    let mut ivtfull: i32 = 0;
    let mut iwrk: i32 = 0;
    let mut j: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut mfound: i32 = 0;
    let mut fallwhy: i32 = 0;
    let mut iwkeng: i32 = 0;
    let mut iiweng: i32 = 0;
    let mut ilo: i32 = 0;
    let mut ihi: i32 = 0;
    let mut ncol: i32 = 0;
    let mut path: i32 = 0;
    let mut ovfl: f32 = zero;
    let mut sval: f32 = zero;
    lwork = -1;
    liwork = -1;
    allsv = (range == EigRange::All);
    valsv = (range == EigRange::Value);
    indsv = (range == EigRange::Index);
    wantz = (jobz == EigJob::Vectors);
    lower = (uplo == Uplo::Lower);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    info = 0;
    if (!(uplo == Uplo::Upper) && !(lower)) {
        info = -(1);
    } else if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(2);
    } else if !((allsv || valsv) || indsv) {
        info = -(3);
    } else if (n < 0) {
        info = -(4);
    } else if (n > 0) {
        if valsv {
            if (vl < zero) {
                info = -(7);
            } else if (vu <= vl) {
                info = -(8);
            }
        } else if indsv {
            if ((il < 1) || (il > imax(1, n))) {
                info = -(9);
            } else if ((iu < imin(n, il)) || (iu > n)) {
                info = -(10);
            }
        }
    }
    if (info == 0) {
        if ((ldz < 1) || (wantz && (ldz < (2 * n)))) {
            info = -(14);
        }
    }
    if (n == 0) {
        lwmin = 1;
        liwmin = 1;
    } else if wantz {
        lwmin = imax(1, (((5 * n) * n) + (37 * n)));
        liwmin = imax(1, (24 * n));
    } else {
        lwmin = imax(1, ((((2 * n) * n) + (37 * n)) + 2));
        liwmin = imax(1, (24 * n));
    }
    if ((info == 0) && !(lquery)) {
        if (lwork < lwmin) {
            info = -(16);
        } else if (liwork < liwmin) {
            info = -(18);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if lquery {
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    ns = 0;
    if (n == 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    ovfl = slamch(MachineParam::OverflowThreshold);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            sval = d[i];
            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                info = (n + 1);
                {
                    return Ok((work[1_i32], iwork[1_i32]));
                }
            }
            if (i < n) {
                sval = e[i];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    info = (n + 1);
                    {
                        return Ok((work[1_i32], iwork[1_i32]));
                    }
                }
            }

            i += st_;
        }
    }
    if (n == 1) {
        iwork[2_i32] = 0;
        sval = (d[1_i32]).abs();
        if (allsv || indsv) {
            ns = 1;
            s[1_i32] = sval;
        } else {
            if ((vl < sval) && (vu >= sval)) {
                ns = 1;
                s[1_i32] = sval;
            }
        }
        if (wantz && (ns > 0)) {
            z[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            z[(2_i32, 1_i32)] = one;
        }
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    idcopy = 1;
    iecopy = (idcopy + n);
    isfull = (iecopy + n);
    if wantz {
        iufull = (isfull + n);
        ivtfull = (iufull + (n * n));
        iwrk = (ivtfull + (n * n));
    } else {
        iufull = (isfull + n);
        ivtfull = (iufull + 1);
        iwrk = (ivtfull + 1);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
        let mut w2_ = vwin(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
        );
        let w2_o = w2_.clone();
        scopy(n, d, 1, &mut w2_, 1);
        vput_(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            &w2_,
            &w2_o,
        );
    }
    if (n > 1) {
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            scopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
    }
    work[((iecopy + n) - 1)] = zero;
    iwkeng = ((lwork - iwrk) + 1);
    iiweng = liwork;
    if wantz {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (n).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (n).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = sbdsvdmr3_work(
                EigJob::Vectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                n,
                &mut w10_,
                n,
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    } else {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = sbdsvdmr3_work(
                EigJob::NoVectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                imax(1, n),
                &mut w10_,
                imax(1, n),
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    }
    if (info < 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    fallwhy = 0;
    if (info > 0) {
        fallwhy = 2;
    } else {
        ovfl = slamch(MachineParam::OverflowThreshold);
        badout = (mfound != n);
        if !(badout) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    sval = work[((isfull + i) - 1)];
                    if !((sval == sval) && ((sval).abs() <= ovfl)) {
                        badout = true;
                    }

                    i += st_;
                }
            }
            if wantz {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }
                                sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
        if badout {
            fallwhy = 3;
        }
    }
    if (fallwhy == 0) {
        path = 1;
    } else {
        {
            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            scopy(n, d, 1, &mut w2_, 1);
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            scopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        work[((iecopy + n) - 1)] = zero;
        info = 0;
        if wantz {
            compc = Compz::Identity;
        } else {
            compc = Compz::NoVectors;
        }
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = ((n) - 1).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), i32::min(w4_n, i32::max(1, (n) - 1)));
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w6_ = mwin(work, (iufull - 1), w6_ld, w6_c);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (ivtfull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (work.len() as i32 - (iwrk - 1)).max(1);
            let mut w10_ = vwin(work, (iwrk - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (iwork.len() as i32 - 0).max(1);
            let mut w12_ = vwin(iwork, 0, i32::min(w12_n, i32::max(1, 8 * (n))));
            let w12_o = w12_.clone();
            let r_ = sbdsdc(
                uplo,
                compc,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                imax(1, n),
                &mut w8_,
                imax(1, n),
                &mut w10_,
                &mut w12_,
            )?;
            info = r_;
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (iecopy - 1),
                i32::min(w4_n, i32::max(1, (n) - 1)),
                &w4_,
                &w4_o,
            );
            mput_(work, (iufull - 1), w6_ld, w6_c, &w6_, &w6_o);
            mput_(work, (ivtfull - 1), w8_ld, w8_c, &w8_, &w8_o);
            vput_(work, (iwrk - 1), w10_n, &w10_, &w10_o);
            vput_(
                iwork,
                0,
                i32::min(w12_n, i32::max(1, 8 * (n))),
                &w12_,
                &w12_o,
            );
        }
        if (info != 0) {
            {
                return Ok((work[1_i32], iwork[1_i32]));
            }
        }
        badout = false;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((idcopy + i) - 1)];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    badout = true;
                }

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }
                            sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if badout {
            info = (n + 2);
            {
                return Ok((work[1_i32], iwork[1_i32]));
            }
        }
        {
            let w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(
                    work.len() as i32 - (idcopy - 1),
                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                ),
            );
            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w4_ = vwin(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w4_o = w4_.clone();
            scopy(n, &w2_, 1, &mut w4_, 1);
            vput_(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    sswap(1, &mut w2_, 1, &mut w4_, 1);
                    vput_(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                if wantz {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        sswap(n, &mut w2_, 1, &mut w4_, 1);
                        vput_(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w2_ = swin(work, (((ivtfull + i) - 1) - 1), n, n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, (((ivtfull + n) - i) - 1), n, n);
                        let w4_o = w4_.clone();
                        sswap(n, &mut w2_, i32::signum(n), &mut w4_, i32::signum(n));
                        sput_(work, (((ivtfull + i) - 1) - 1), n, n, &w2_, &w2_o);
                        sput_(work, (((ivtfull + n) - i) - 1), n, n, &w4_, &w4_o);
                    }
                }

                i += st_;
            }
        }
        path = fallwhy;
    }
    iwork[2_i32] = path;
    if allsv {
        ilo = 1;
        ihi = n;
    } else if indsv {
        ilo = ((n - iu) + 1);
        ihi = ((n - il) + 1);
    } else {
        ilo = (n + 1);
        ihi = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((isfull + i) - 1)];
                if ((sval >= vl) && (sval < vu)) {
                    if (i < ilo) {
                        ilo = i;
                    }
                    if (i > ihi) {
                        ihi = i;
                    }
                }

                i += st_;
            }
        }
    }
    if (ihi >= ilo) {
        ns = ((ihi - ilo) + 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = work[((isfull + ihi) - i)];

                i += st_;
            }
        }
        if wantz {
            ncol = ns;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, ncol, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(i, j)] = work[(((iufull + ((ihi - j) * n)) + i) - 1)];
                            z[((n + i), j)] = work[((ivtfull + ((i - 1) * n)) + (ihi - j))];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
    } else {
        ns = 0;
    }
    {
        return Ok((work[1_i32], iwork[1_i32]));
    }

    Ok((work[1_i32], iwork[1_i32]))
}

/// Real Single Precision implementation of `sbdsvdmr3`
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
pub fn sbdsvdmr3(
    uplo: Uplo,
    jobz: EigJob,
    range: EigRange,
    n: i32,
    d: &Fa<f32>,
    e: &Fa<f32>,
    vl: f32,
    vu: f32,
    il: i32,
    iu: i32,
    mut s: &mut Fa<f32>,
    mut z: &mut Fa<f32>,
    ldz: i32,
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
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut allsv: bool = false;
    let mut badout: bool = false;
    let mut indsv: bool = false;
    let mut lower: bool = false;
    let mut lquery: bool = false;
    let mut valsv: bool = false;
    let mut wantz: bool = false;
    let mut compc: Compz = Compz::NoVectors;
    let mut i: i32 = 0;
    let mut idcopy: i32 = 0;
    let mut iecopy: i32 = 0;
    let mut isfull: i32 = 0;
    let mut iufull: i32 = 0;
    let mut ivtfull: i32 = 0;
    let mut iwrk: i32 = 0;
    let mut j: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut mfound: i32 = 0;
    let mut fallwhy: i32 = 0;
    let mut iwkeng: i32 = 0;
    let mut iiweng: i32 = 0;
    let mut ilo: i32 = 0;
    let mut ihi: i32 = 0;
    let mut ncol: i32 = 0;
    let mut path: i32 = 0;
    let mut ovfl: f32 = zero;
    let mut sval: f32 = zero;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    allsv = (range == EigRange::All);
    valsv = (range == EigRange::Value);
    indsv = (range == EigRange::Index);
    wantz = (jobz == EigJob::Vectors);
    lower = (uplo == Uplo::Lower);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    info = 0;
    if (!(uplo == Uplo::Upper) && !(lower)) {
        info = -(1);
    } else if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(2);
    } else if !((allsv || valsv) || indsv) {
        info = -(3);
    } else if (n < 0) {
        info = -(4);
    } else if (n > 0) {
        if valsv {
            if (vl < zero) {
                info = -(7);
            } else if (vu <= vl) {
                info = -(8);
            }
        } else if indsv {
            if ((il < 1) || (il > imax(1, n))) {
                info = -(9);
            } else if ((iu < imin(n, il)) || (iu > n)) {
                info = -(10);
            }
        }
    }
    if (info == 0) {
        if ((ldz < 1) || (wantz && (ldz < (2 * n)))) {
            info = -(14);
        }
    }
    if (n == 0) {
        lwmin = 1;
        liwmin = 1;
    } else if wantz {
        lwmin = imax(1, (((5 * n) * n) + (37 * n)));
        liwmin = imax(1, (24 * n));
    } else {
        lwmin = imax(1, ((((2 * n) * n) + (37 * n)) + 2));
        liwmin = imax(1, (24 * n));
    }
    if ((info == 0) && !(lquery)) {
        if (lwork < lwmin) {
            info = -(16);
        } else if (liwork < liwmin) {
            info = -(18);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ns, info));
        }
    }
    if lquery {
        work[1_i32] = {
            let r_ = sroundup_lwork(lwmin);
            r_
        };
        iwork[1_i32] = liwmin;
        {
            return Ok((ns, info));
        }
    }
    ns = 0;
    if (n == 0) {
        {
            return Ok((ns, info));
        }
    }
    ovfl = slamch(MachineParam::OverflowThreshold);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            sval = d[i];
            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                info = (n + 1);
                {
                    return Ok((ns, info));
                }
            }
            if (i < n) {
                sval = e[i];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    info = (n + 1);
                    {
                        return Ok((ns, info));
                    }
                }
            }

            i += st_;
        }
    }
    if (n == 1) {
        iwork[2_i32] = 0;
        sval = (d[1_i32]).abs();
        if (allsv || indsv) {
            ns = 1;
            s[1_i32] = sval;
        } else {
            if ((vl < sval) && (vu >= sval)) {
                ns = 1;
                s[1_i32] = sval;
            }
        }
        if (wantz && (ns > 0)) {
            z[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            z[(2_i32, 1_i32)] = one;
        }
        {
            return Ok((ns, info));
        }
    }
    idcopy = 1;
    iecopy = (idcopy + n);
    isfull = (iecopy + n);
    if wantz {
        iufull = (isfull + n);
        ivtfull = (iufull + (n * n));
        iwrk = (ivtfull + (n * n));
    } else {
        iufull = (isfull + n);
        ivtfull = (iufull + 1);
        iwrk = (ivtfull + 1);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
        let mut w2_ = vwin(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
        );
        let w2_o = w2_.clone();
        scopy(n, d, 1, &mut w2_, 1);
        vput_(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            &w2_,
            &w2_o,
        );
    }
    if (n > 1) {
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            scopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
    }
    work[((iecopy + n) - 1)] = zero;
    iwkeng = ((lwork - iwrk) + 1);
    iiweng = liwork;
    if wantz {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (n).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (n).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = sbdsvdmr3_work(
                EigJob::Vectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                n,
                &mut w10_,
                n,
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    } else {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = sbdsvdmr3_work(
                EigJob::NoVectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                imax(1, n),
                &mut w10_,
                imax(1, n),
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    }
    if (info < 0) {
        {
            return Ok((ns, info));
        }
    }
    fallwhy = 0;
    if (info > 0) {
        fallwhy = 2;
    } else {
        ovfl = slamch(MachineParam::OverflowThreshold);
        badout = (mfound != n);
        if !(badout) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    sval = work[((isfull + i) - 1)];
                    if !((sval == sval) && ((sval).abs() <= ovfl)) {
                        badout = true;
                    }

                    i += st_;
                }
            }
            if wantz {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }
                                sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
        if badout {
            fallwhy = 3;
        }
    }
    if (fallwhy == 0) {
        path = 1;
    } else {
        {
            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            scopy(n, d, 1, &mut w2_, 1);
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            scopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        work[((iecopy + n) - 1)] = zero;
        info = 0;
        if wantz {
            compc = Compz::Identity;
        } else {
            compc = Compz::NoVectors;
        }
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = ((n) - 1).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), i32::min(w4_n, i32::max(1, (n) - 1)));
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w6_ = mwin(work, (iufull - 1), w6_ld, w6_c);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (ivtfull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (work.len() as i32 - (iwrk - 1)).max(1);
            let mut w10_ = vwin(work, (iwrk - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (iwork.len() as i32 - 0).max(1);
            let mut w12_ = vwin(iwork, 0, i32::min(w12_n, i32::max(1, 8 * (n))));
            let w12_o = w12_.clone();
            let r_ = sbdsdc(
                uplo,
                compc,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                imax(1, n),
                &mut w8_,
                imax(1, n),
                &mut w10_,
                &mut w12_,
            )?;
            info = r_;
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (iecopy - 1),
                i32::min(w4_n, i32::max(1, (n) - 1)),
                &w4_,
                &w4_o,
            );
            mput_(work, (iufull - 1), w6_ld, w6_c, &w6_, &w6_o);
            mput_(work, (ivtfull - 1), w8_ld, w8_c, &w8_, &w8_o);
            vput_(work, (iwrk - 1), w10_n, &w10_, &w10_o);
            vput_(
                iwork,
                0,
                i32::min(w12_n, i32::max(1, 8 * (n))),
                &w12_,
                &w12_o,
            );
        }
        if (info != 0) {
            {
                return Ok((ns, info));
            }
        }
        badout = false;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((idcopy + i) - 1)];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    badout = true;
                }

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }
                            sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if badout {
            info = (n + 2);
            {
                return Ok((ns, info));
            }
        }
        {
            let w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(
                    work.len() as i32 - (idcopy - 1),
                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                ),
            );
            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w4_ = vwin(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w4_o = w4_.clone();
            scopy(n, &w2_, 1, &mut w4_, 1);
            vput_(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    sswap(1, &mut w2_, 1, &mut w4_, 1);
                    vput_(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                if wantz {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        sswap(n, &mut w2_, 1, &mut w4_, 1);
                        vput_(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w2_ = swin(work, (((ivtfull + i) - 1) - 1), n, n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, (((ivtfull + n) - i) - 1), n, n);
                        let w4_o = w4_.clone();
                        sswap(n, &mut w2_, i32::signum(n), &mut w4_, i32::signum(n));
                        sput_(work, (((ivtfull + i) - 1) - 1), n, n, &w2_, &w2_o);
                        sput_(work, (((ivtfull + n) - i) - 1), n, n, &w4_, &w4_o);
                    }
                }

                i += st_;
            }
        }
        path = fallwhy;
    }
    iwork[2_i32] = path;
    if allsv {
        ilo = 1;
        ihi = n;
    } else if indsv {
        ilo = ((n - iu) + 1);
        ihi = ((n - il) + 1);
    } else {
        ilo = (n + 1);
        ihi = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((isfull + i) - 1)];
                if ((sval >= vl) && (sval < vu)) {
                    if (i < ilo) {
                        ilo = i;
                    }
                    if (i > ihi) {
                        ihi = i;
                    }
                }

                i += st_;
            }
        }
    }
    if (ihi >= ilo) {
        ns = ((ihi - ilo) + 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = work[((isfull + ihi) - i)];

                i += st_;
            }
        }
        if wantz {
            ncol = ns;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, ncol, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(i, j)] = work[(((iufull + ((ihi - j) * n)) + i) - 1)];
                            z[((n + i), j)] = work[((ivtfull + ((i - 1) * n)) + (ihi - j))];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
    } else {
        ns = 0;
    }
    {
        return Ok((ns, info));
    }

    Ok((ns, info))
}

/// Real Double Precision implementation of `dbdsvdmr3`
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
pub fn dbdsvdmr3_work_size(
    uplo: Uplo,
    jobz: EigJob,
    range: EigRange,
    n: i32,
    vl: f64,
    vu: f64,
    il: i32,
    iu: i32,
    ldz: i32,
) -> Result<(f64, i32)> {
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
    let mut s_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let s = &mut s_s;
    let mut z_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut allsv: bool = false;
    let mut badout: bool = false;
    let mut indsv: bool = false;
    let mut lower: bool = false;
    let mut lquery: bool = false;
    let mut valsv: bool = false;
    let mut wantz: bool = false;
    let mut compc: Compz = Compz::NoVectors;
    let mut i: i32 = 0;
    let mut idcopy: i32 = 0;
    let mut iecopy: i32 = 0;
    let mut isfull: i32 = 0;
    let mut iufull: i32 = 0;
    let mut ivtfull: i32 = 0;
    let mut iwrk: i32 = 0;
    let mut j: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut mfound: i32 = 0;
    let mut fallwhy: i32 = 0;
    let mut iwkeng: i32 = 0;
    let mut iiweng: i32 = 0;
    let mut ilo: i32 = 0;
    let mut ihi: i32 = 0;
    let mut ncol: i32 = 0;
    let mut path: i32 = 0;
    let mut ovfl: f64 = zero;
    let mut sval: f64 = zero;
    lwork = -1;
    liwork = -1;
    allsv = (range == EigRange::All);
    valsv = (range == EigRange::Value);
    indsv = (range == EigRange::Index);
    wantz = (jobz == EigJob::Vectors);
    lower = (uplo == Uplo::Lower);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    info = 0;
    if (!(uplo == Uplo::Upper) && !(lower)) {
        info = -(1);
    } else if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(2);
    } else if !((allsv || valsv) || indsv) {
        info = -(3);
    } else if (n < 0) {
        info = -(4);
    } else if (n > 0) {
        if valsv {
            if (vl < zero) {
                info = -(7);
            } else if (vu <= vl) {
                info = -(8);
            }
        } else if indsv {
            if ((il < 1) || (il > imax(1, n))) {
                info = -(9);
            } else if ((iu < imin(n, il)) || (iu > n)) {
                info = -(10);
            }
        }
    }
    if (info == 0) {
        if ((ldz < 1) || (wantz && (ldz < (2 * n)))) {
            info = -(14);
        }
    }
    if (n == 0) {
        lwmin = 1;
        liwmin = 1;
    } else if wantz {
        lwmin = imax(1, (((5 * n) * n) + (37 * n)));
        liwmin = imax(1, (24 * n));
    } else {
        lwmin = imax(1, ((((2 * n) * n) + (37 * n)) + 2));
        liwmin = imax(1, (24 * n));
    }
    if ((info == 0) && !(lquery)) {
        if (lwork < lwmin) {
            info = -(16);
        } else if (liwork < liwmin) {
            info = -(18);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    if lquery {
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    ns = 0;
    if (n == 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    ovfl = dlamch(MachineParam::OverflowThreshold);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            sval = d[i];
            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                info = (n + 1);
                {
                    return Ok((work[1_i32], iwork[1_i32]));
                }
            }
            if (i < n) {
                sval = e[i];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    info = (n + 1);
                    {
                        return Ok((work[1_i32], iwork[1_i32]));
                    }
                }
            }

            i += st_;
        }
    }
    if (n == 1) {
        iwork[2_i32] = 0;
        sval = (d[1_i32]).abs();
        if (allsv || indsv) {
            ns = 1;
            s[1_i32] = sval;
        } else {
            if ((vl < sval) && (vu >= sval)) {
                ns = 1;
                s[1_i32] = sval;
            }
        }
        if (wantz && (ns > 0)) {
            z[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            z[(2_i32, 1_i32)] = one;
        }
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    idcopy = 1;
    iecopy = (idcopy + n);
    isfull = (iecopy + n);
    if wantz {
        iufull = (isfull + n);
        ivtfull = (iufull + (n * n));
        iwrk = (ivtfull + (n * n));
    } else {
        iufull = (isfull + n);
        ivtfull = (iufull + 1);
        iwrk = (ivtfull + 1);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
        let mut w2_ = vwin(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
        );
        let w2_o = w2_.clone();
        dcopy(n, d, 1, &mut w2_, 1);
        vput_(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            &w2_,
            &w2_o,
        );
    }
    if (n > 1) {
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            dcopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
    }
    work[((iecopy + n) - 1)] = zero;
    iwkeng = ((lwork - iwrk) + 1);
    iiweng = liwork;
    if wantz {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (n).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (n).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = dbdsvdmr3_work(
                EigJob::Vectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                n,
                &mut w10_,
                n,
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    } else {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = dbdsvdmr3_work(
                EigJob::NoVectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                imax(1, n),
                &mut w10_,
                imax(1, n),
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    }
    if (info < 0) {
        {
            return Ok((work[1_i32], iwork[1_i32]));
        }
    }
    fallwhy = 0;
    if (info > 0) {
        fallwhy = 2;
    } else {
        ovfl = dlamch(MachineParam::OverflowThreshold);
        badout = (mfound != n);
        if !(badout) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    sval = work[((isfull + i) - 1)];
                    if !((sval == sval) && ((sval).abs() <= ovfl)) {
                        badout = true;
                    }

                    i += st_;
                }
            }
            if wantz {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }
                                sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
        if badout {
            fallwhy = 3;
        }
    }
    if (fallwhy == 0) {
        path = 1;
    } else {
        {
            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            dcopy(n, d, 1, &mut w2_, 1);
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            dcopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        work[((iecopy + n) - 1)] = zero;
        info = 0;
        if wantz {
            compc = Compz::Identity;
        } else {
            compc = Compz::NoVectors;
        }
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = ((n) - 1).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), i32::min(w4_n, i32::max(1, (n) - 1)));
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w6_ = mwin(work, (iufull - 1), w6_ld, w6_c);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (ivtfull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (work.len() as i32 - (iwrk - 1)).max(1);
            let mut w10_ = vwin(work, (iwrk - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (iwork.len() as i32 - 0).max(1);
            let mut w12_ = vwin(iwork, 0, i32::min(w12_n, i32::max(1, 8 * (n))));
            let w12_o = w12_.clone();
            let r_ = dbdsdc(
                uplo,
                compc,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                imax(1, n),
                &mut w8_,
                imax(1, n),
                &mut w10_,
                &mut w12_,
            )?;
            info = r_;
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (iecopy - 1),
                i32::min(w4_n, i32::max(1, (n) - 1)),
                &w4_,
                &w4_o,
            );
            mput_(work, (iufull - 1), w6_ld, w6_c, &w6_, &w6_o);
            mput_(work, (ivtfull - 1), w8_ld, w8_c, &w8_, &w8_o);
            vput_(work, (iwrk - 1), w10_n, &w10_, &w10_o);
            vput_(
                iwork,
                0,
                i32::min(w12_n, i32::max(1, 8 * (n))),
                &w12_,
                &w12_o,
            );
        }
        if (info != 0) {
            {
                return Ok((work[1_i32], iwork[1_i32]));
            }
        }
        badout = false;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((idcopy + i) - 1)];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    badout = true;
                }

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }
                            sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if badout {
            info = (n + 2);
            {
                return Ok((work[1_i32], iwork[1_i32]));
            }
        }
        {
            let w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(
                    work.len() as i32 - (idcopy - 1),
                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                ),
            );
            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w4_ = vwin(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w4_o = w4_.clone();
            dcopy(n, &w2_, 1, &mut w4_, 1);
            vput_(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dswap(1, &mut w2_, 1, &mut w4_, 1);
                    vput_(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                if wantz {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        dswap(n, &mut w2_, 1, &mut w4_, 1);
                        vput_(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w2_ = swin(work, (((ivtfull + i) - 1) - 1), n, n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, (((ivtfull + n) - i) - 1), n, n);
                        let w4_o = w4_.clone();
                        dswap(n, &mut w2_, i32::signum(n), &mut w4_, i32::signum(n));
                        sput_(work, (((ivtfull + i) - 1) - 1), n, n, &w2_, &w2_o);
                        sput_(work, (((ivtfull + n) - i) - 1), n, n, &w4_, &w4_o);
                    }
                }

                i += st_;
            }
        }
        path = fallwhy;
    }
    iwork[2_i32] = path;
    if allsv {
        ilo = 1;
        ihi = n;
    } else if indsv {
        ilo = ((n - iu) + 1);
        ihi = ((n - il) + 1);
    } else {
        ilo = (n + 1);
        ihi = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((isfull + i) - 1)];
                if ((sval >= vl) && (sval < vu)) {
                    if (i < ilo) {
                        ilo = i;
                    }
                    if (i > ihi) {
                        ihi = i;
                    }
                }

                i += st_;
            }
        }
    }
    if (ihi >= ilo) {
        ns = ((ihi - ilo) + 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = work[((isfull + ihi) - i)];

                i += st_;
            }
        }
        if wantz {
            ncol = ns;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, ncol, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(i, j)] = work[(((iufull + ((ihi - j) * n)) + i) - 1)];
                            z[((n + i), j)] = work[((ivtfull + ((i - 1) * n)) + (ihi - j))];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
    } else {
        ns = 0;
    }
    {
        return Ok((work[1_i32], iwork[1_i32]));
    }

    Ok((work[1_i32], iwork[1_i32]))
}

/// Real Double Precision implementation of `dbdsvdmr3`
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
pub fn dbdsvdmr3(
    uplo: Uplo,
    jobz: EigJob,
    range: EigRange,
    n: i32,
    d: &Fa<f64>,
    e: &Fa<f64>,
    vl: f64,
    vu: f64,
    il: i32,
    iu: i32,
    mut s: &mut Fa<f64>,
    mut z: &mut Fa<f64>,
    ldz: i32,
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
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut allsv: bool = false;
    let mut badout: bool = false;
    let mut indsv: bool = false;
    let mut lower: bool = false;
    let mut lquery: bool = false;
    let mut valsv: bool = false;
    let mut wantz: bool = false;
    let mut compc: Compz = Compz::NoVectors;
    let mut i: i32 = 0;
    let mut idcopy: i32 = 0;
    let mut iecopy: i32 = 0;
    let mut isfull: i32 = 0;
    let mut iufull: i32 = 0;
    let mut ivtfull: i32 = 0;
    let mut iwrk: i32 = 0;
    let mut j: i32 = 0;
    let mut lwmin: i32 = 0;
    let mut liwmin: i32 = 0;
    let mut mfound: i32 = 0;
    let mut fallwhy: i32 = 0;
    let mut iwkeng: i32 = 0;
    let mut iiweng: i32 = 0;
    let mut ilo: i32 = 0;
    let mut ihi: i32 = 0;
    let mut ncol: i32 = 0;
    let mut path: i32 = 0;
    let mut ovfl: f64 = zero;
    let mut sval: f64 = zero;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    allsv = (range == EigRange::All);
    valsv = (range == EigRange::Value);
    indsv = (range == EigRange::Index);
    wantz = (jobz == EigJob::Vectors);
    lower = (uplo == Uplo::Lower);
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    info = 0;
    if (!(uplo == Uplo::Upper) && !(lower)) {
        info = -(1);
    } else if !(wantz || (jobz == EigJob::NoVectors)) {
        info = -(2);
    } else if !((allsv || valsv) || indsv) {
        info = -(3);
    } else if (n < 0) {
        info = -(4);
    } else if (n > 0) {
        if valsv {
            if (vl < zero) {
                info = -(7);
            } else if (vu <= vl) {
                info = -(8);
            }
        } else if indsv {
            if ((il < 1) || (il > imax(1, n))) {
                info = -(9);
            } else if ((iu < imin(n, il)) || (iu > n)) {
                info = -(10);
            }
        }
    }
    if (info == 0) {
        if ((ldz < 1) || (wantz && (ldz < (2 * n)))) {
            info = -(14);
        }
    }
    if (n == 0) {
        lwmin = 1;
        liwmin = 1;
    } else if wantz {
        lwmin = imax(1, (((5 * n) * n) + (37 * n)));
        liwmin = imax(1, (24 * n));
    } else {
        lwmin = imax(1, ((((2 * n) * n) + (37 * n)) + 2));
        liwmin = imax(1, (24 * n));
    }
    if ((info == 0) && !(lquery)) {
        if (lwork < lwmin) {
            info = -(16);
        } else if (liwork < liwmin) {
            info = -(18);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ns, info));
        }
    }
    if lquery {
        work[1_i32] = fr(lwmin);
        iwork[1_i32] = liwmin;
        {
            return Ok((ns, info));
        }
    }
    ns = 0;
    if (n == 0) {
        {
            return Ok((ns, info));
        }
    }
    ovfl = dlamch(MachineParam::OverflowThreshold);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            sval = d[i];
            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                info = (n + 1);
                {
                    return Ok((ns, info));
                }
            }
            if (i < n) {
                sval = e[i];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    info = (n + 1);
                    {
                        return Ok((ns, info));
                    }
                }
            }

            i += st_;
        }
    }
    if (n == 1) {
        iwork[2_i32] = 0;
        sval = (d[1_i32]).abs();
        if (allsv || indsv) {
            ns = 1;
            s[1_i32] = sval;
        } else {
            if ((vl < sval) && (vu >= sval)) {
                ns = 1;
                s[1_i32] = sval;
            }
        }
        if (wantz && (ns > 0)) {
            z[(1_i32, 1_i32)] = fsign(one, d[1_i32]);
            z[(2_i32, 1_i32)] = one;
        }
        {
            return Ok((ns, info));
        }
    }
    idcopy = 1;
    iecopy = (idcopy + n);
    isfull = (iecopy + n);
    if wantz {
        iufull = (isfull + n);
        ivtfull = (iufull + (n * n));
        iwrk = (ivtfull + (n * n));
    } else {
        iufull = (isfull + n);
        ivtfull = (iufull + 1);
        iwrk = (ivtfull + 1);
    }
    {
        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
        let mut w2_ = vwin(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
        );
        let w2_o = w2_.clone();
        dcopy(n, d, 1, &mut w2_, 1);
        vput_(
            work,
            (idcopy - 1),
            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            &w2_,
            &w2_o,
        );
    }
    if (n > 1) {
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            dcopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
    }
    work[((iecopy + n) - 1)] = zero;
    iwkeng = ((lwork - iwrk) + 1);
    iiweng = liwork;
    if wantz {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (n).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (n).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = dbdsvdmr3_work(
                EigJob::Vectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                n,
                &mut w10_,
                n,
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    } else {
        {
            let w2_n = (work.len() as i32 - (idcopy - 1)).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), w2_n);
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (iecopy - 1)).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (work.len() as i32 - (isfull - 1)).max(1);
            let mut w6_ = vwin(work, (isfull - 1), w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (iufull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w10_ = mwin(work, (ivtfull - 1), w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (iwkeng).max(1);
            let mut w12_ = vwin(work, (iwrk - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = (iiweng).max(1);
            let mut w14_ = vwin(iwork, 0, w14_n);
            let w14_o = w14_.clone();
            let t_ = dbdsvdmr3_work(
                EigJob::NoVectors,
                uplo,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                imax(1, n),
                &mut w10_,
                imax(1, n),
                &mut w12_,
                &mut w14_,
            )?;
            mfound = t_.0;
            info = t_.1;
            vput_(work, (idcopy - 1), w2_n, &w2_, &w2_o);
            vput_(work, (iecopy - 1), w4_n, &w4_, &w4_o);
            vput_(work, (isfull - 1), w6_n, &w6_, &w6_o);
            mput_(work, (iufull - 1), w8_ld, w8_c, &w8_, &w8_o);
            mput_(work, (ivtfull - 1), w10_ld, w10_c, &w10_, &w10_o);
            vput_(work, (iwrk - 1), w12_n, &w12_, &w12_o);
            vput_(iwork, 0, w14_n, &w14_, &w14_o);
        }
    }
    if (info < 0) {
        {
            return Ok((ns, info));
        }
    }
    fallwhy = 0;
    if (info > 0) {
        fallwhy = 2;
    } else {
        ovfl = dlamch(MachineParam::OverflowThreshold);
        badout = (mfound != n);
        if !(badout) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    sval = work[((isfull + i) - 1)];
                    if !((sval == sval) && ((sval).abs() <= ovfl)) {
                        badout = true;
                    }

                    i += st_;
                }
            }
            if wantz {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }
                                sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                    badout = true;
                                }

                                i += st_;
                            }
                        }

                        j += st_;
                    }
                }
            }
        }
        if badout {
            fallwhy = 3;
        }
    }
    if (fallwhy == 0) {
        path = 1;
    } else {
        {
            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            dcopy(n, d, 1, &mut w2_, 1);
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_n = (1 + (((n - 1) - 1) * i32::abs((1)))).max(1);
            let mut w2_ = vwin(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
            );
            let w2_o = w2_.clone();
            dcopy((n - 1), e, 1, &mut w2_, 1);
            vput_(
                work,
                (iecopy - 1),
                i32::min(w2_n, i32::max(1, 1 + ((n - 1) - 1) * i32::abs((1)))),
                &w2_,
                &w2_o,
            );
        }
        work[((iecopy + n) - 1)] = zero;
        info = 0;
        if wantz {
            compc = Compz::Identity;
        } else {
            compc = Compz::NoVectors;
        }
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, (idcopy - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = ((n) - 1).max(1);
            let mut w4_ = vwin(work, (iecopy - 1), i32::min(w4_n, i32::max(1, (n) - 1)));
            let w4_o = w4_.clone();
            let (w6_ld, w6_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (iufull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w6_ = mwin(work, (iufull - 1), w6_ld, w6_c);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (imax(1, n)).max(1),
                (((work.len() as i32 - (ivtfull - 1)).max(1) + (imax(1, n)).max(1) - 1)
                    / (imax(1, n)).max(1))
                .max(1),
            );
            let mut w8_ = mwin(work, (ivtfull - 1), w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (work.len() as i32 - (iwrk - 1)).max(1);
            let mut w10_ = vwin(work, (iwrk - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (iwork.len() as i32 - 0).max(1);
            let mut w12_ = vwin(iwork, 0, i32::min(w12_n, i32::max(1, 8 * (n))));
            let w12_o = w12_.clone();
            let r_ = dbdsdc(
                uplo,
                compc,
                n,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                imax(1, n),
                &mut w8_,
                imax(1, n),
                &mut w10_,
                &mut w12_,
            )?;
            info = r_;
            vput_(
                work,
                (idcopy - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (iecopy - 1),
                i32::min(w4_n, i32::max(1, (n) - 1)),
                &w4_,
                &w4_o,
            );
            mput_(work, (iufull - 1), w6_ld, w6_c, &w6_, &w6_o);
            mput_(work, (ivtfull - 1), w8_ld, w8_c, &w8_, &w8_o);
            vput_(work, (iwrk - 1), w10_n, &w10_, &w10_o);
            vput_(
                iwork,
                0,
                i32::min(w12_n, i32::max(1, 8 * (n))),
                &w12_,
                &w12_o,
            );
        }
        if (info != 0) {
            {
                return Ok((ns, info));
            }
        }
        badout = false;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((idcopy + i) - 1)];
                if !((sval == sval) && ((sval).abs() <= ovfl)) {
                    badout = true;
                }

                i += st_;
            }
        }
        if wantz {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            sval = work[(((iufull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }
                            sval = work[(((ivtfull + ((j - 1) * n)) + i) - 1)];
                            if !((sval == sval) && ((sval).abs() <= ovfl)) {
                                badout = true;
                            }

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
        if badout {
            info = (n + 2);
            {
                return Ok((ns, info));
            }
        }
        {
            let w2_ = vwin(
                work,
                (idcopy - 1),
                i32::min(
                    work.len() as i32 - (idcopy - 1),
                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                ),
            );
            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
            let mut w4_ = vwin(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
            );
            let w4_o = w4_.clone();
            dcopy(n, &w2_, 1, &mut w4_, 1);
            vput_(
                work,
                (isfull - 1),
                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let w2_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (1 + (((1) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dswap(1, &mut w2_, 1, &mut w4_, 1);
                    vput_(
                        work,
                        (((isfull + i) - 1) - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        work,
                        (((isfull + n) - i) - 1),
                        i32::min(w4_n, i32::max(1, 1 + ((1) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
                if wantz {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w4_o = w4_.clone();
                        dswap(n, &mut w2_, 1, &mut w4_, 1);
                        vput_(
                            work,
                            ((iufull + ((i - 1) * n)) - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((iufull + ((n - i) * n)) - 1),
                            i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w2_ = swin(work, (((ivtfull + i) - 1) - 1), n, n);
                        let w2_o = w2_.clone();
                        let w4_n = (1 + (((n) - 1) * i32::abs((n)))).max(1);
                        let mut w4_ = swin(work, (((ivtfull + n) - i) - 1), n, n);
                        let w4_o = w4_.clone();
                        dswap(n, &mut w2_, i32::signum(n), &mut w4_, i32::signum(n));
                        sput_(work, (((ivtfull + i) - 1) - 1), n, n, &w2_, &w2_o);
                        sput_(work, (((ivtfull + n) - i) - 1), n, n, &w4_, &w4_o);
                    }
                }

                i += st_;
            }
        }
        path = fallwhy;
    }
    iwork[2_i32] = path;
    if allsv {
        ilo = 1;
        ihi = n;
    } else if indsv {
        ilo = ((n - iu) + 1);
        ihi = ((n - il) + 1);
    } else {
        ilo = (n + 1);
        ihi = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                sval = work[((isfull + i) - 1)];
                if ((sval >= vl) && (sval < vu)) {
                    if (i < ilo) {
                        ilo = i;
                    }
                    if (i > ihi) {
                        ihi = i;
                    }
                }

                i += st_;
            }
        }
    }
    if (ihi >= ilo) {
        ns = ((ihi - ilo) + 1);
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                s[i] = work[((isfull + ihi) - i)];

                i += st_;
            }
        }
        if wantz {
            ncol = ns;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, ncol, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(i, j)] = work[(((iufull + ((ihi - j) * n)) + i) - 1)];
                            z[((n + i), j)] = work[((ivtfull + ((i - 1) * n)) + (ihi - j))];

                            i += st_;
                        }
                    }

                    j += st_;
                }
            }
        }
    } else {
        ns = 0;
    }
    {
        return Ok((ns, info));
    }

    Ok((ns, info))
}
