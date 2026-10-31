//! Generates the test matrices for the generalized Sylvester equation, with known eigenvalue condition numbers.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATM6 generates test matrices for the generalized eigenvalue
//! problem, their corresponding right and left eigenvector matrices,
//! and also reciprocal condition numbers for all eigenvalues and
//! the reciprocal condition numbers of eigenvectors corresponding to
//! the 1th and 5th eigenvalues.
//!
//! Test Matrices
//! =============
//!
//! Two kinds of test matrix pairs
//!
//! (A, B) = inverse(YH) * (Da, Db) * inverse(X)
//!
//! are used in the tests:
//!
//! Type 1:
//! Da = 1+a   0    0    0    0    Db = 1   0   0   0   0
//! 0   2+a   0    0    0         0   1   0   0   0
//! 0    0   3+a   0    0         0   0   1   0   0
//! 0    0    0   4+a   0         0   0   0   1   0
//! 0    0    0    0   5+a ,      0   0   0   0   1 , and
//!
//! Type 2:
//! Da =  1   -1    0    0    0    Db = 1   0   0   0   0
//! 1    1    0    0    0         0   1   0   0   0
//! 0    0    1    0    0         0   0   1   0   0
//! 0    0    0   1+a  1+b        0   0   0   1   0
//! 0    0    0  -1-b  1+a ,      0   0   0   0   1 .
//!
//! In both cases the same inverse(YH) and inverse(X) are used to compute
//! (A, B), giving the exact eigenvectors to (A,B) as (YH, X):
//!
//! YH:  =  1    0   -y    y   -y    X =  1   0  -x  -x   x
//! 0    1   -y    y   -y         0   1   x  -x  -x
//! 0    0    1    0    0         0   0   1   0   0
//! 0    0    0    1    0         0   0   0   1   0
//! 0    0    0    0    1,        0   0   0   0   1 ,
//!
//! where a, b, x and y will have all values independently of each other.
//!
//! # Arguments
//! - `type_`: `[in]`
//!   Type: INTEGER
//!   Specifies the problem type (see further details).
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Size of the matrices A and B.
//! - `a`: `[out]`
//!   Type: REAL array, dimension (LDA, N).
//!   On exit A N-by-N is initialized according to TYPE.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of A and of B.
//! - `b`: `[out]`
//!   Type: REAL array, dimension (LDA, N).
//!   On exit B N-by-N is initialized according to TYPE.
//! - `x`: `[out]`
//!   Type: REAL array, dimension (LDX, N).
//!   On exit X is the N-by-N matrix of right eigenvectors.
//! - `ldx`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of X.
//! - `y`: `[out]`
//!   Type: REAL array, dimension (LDY, N).
//!   On exit Y is the N-by-N matrix of left eigenvectors.
//! - `ldy`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of Y.
//! - `alpha`: `[in]`
//!   Type: REAL
//! - `beta`: `[in]`
//!   Type: REAL
//!   Weighting constants for matrix A.
//! - `wx`: `[in]`
//!   Type: REAL
//!   Constant for right eigenvector matrix.
//! - `wy`: `[in]`
//!   Type: REAL
//!   Constant for left eigenvector matrix.
//! - `s`: `[out]`
//!   Type: REAL array, dimension (N)
//!   S(i) is the reciprocal condition number for eigenvalue i.
//! - `dif`: `[out]`
//!   Type: REAL array, dimension (N)
//!   DIF(i) is the reciprocal condition number for eigenvector i.
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).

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
use crate::gesvd::{cgesvd, dgesvd, sgesvd, zgesvd};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lakf2::{clakf2, dlakf2, slakf2, zlakf2};
use crate::lamch::MachineParam;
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

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
#[allow(dead_code)]
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num_core::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

/// Complex `SIN`, as glibc's `csin` evaluates it for finite arguments.
#[allow(dead_code)]
fn csin_<R: RealScalar>(z: Complex<R>) -> Complex<R> {
    Complex::new(z.im.cosh() * z.re.sin(), z.im.sinh() * z.re.cos())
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

/// Real Single Precision implementation of `slatm6`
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
pub fn slatm6(
    type_: i32,
    n: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut y: &mut Fa<f32>,
    ldy: i32,
    alpha: f32,
    beta: f32,
    wx: f32,
    wy: f32,
    mut s: &mut Fa<f32>,
    mut dif: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut info: i32 = 0;
    let mut j: i32 = 0;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; (100) as usize], &[(100) as usize]);
    let work = &mut work_s;
    let mut z_s: Fa<f32> = FortranArray::new(
        &vec![zero; ((12) * (12)) as usize],
        &[(12) as usize, (12) as usize],
    );
    let z = &mut z_s;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (i == j) {
                        a[(i, i)] = (fr(i) + alpha);
                        b[(i, i)] = one;
                    } else {
                        a[(i, j)] = zero;
                        b[(i, j)] = zero;
                    }

                    j += st_;
                }
            }

            i += st_;
        }
    }
    {
        slacpy(None, n, n, b, lda, y, ldy);
    }
    y[(3_i32, 1_i32)] = -(wy);
    y[(4_i32, 1_i32)] = wy;
    y[(5_i32, 1_i32)] = -(wy);
    y[(3_i32, 2_i32)] = -(wy);
    y[(4_i32, 2_i32)] = wy;
    y[(5_i32, 2_i32)] = -(wy);
    {
        slacpy(None, n, n, b, lda, x, ldx);
    }
    x[(1_i32, 3_i32)] = -(wx);
    x[(1_i32, 4_i32)] = -(wx);
    x[(1_i32, 5_i32)] = wx;
    x[(2_i32, 3_i32)] = wx;
    x[(2_i32, 4_i32)] = -(wx);
    x[(2_i32, 5_i32)] = -(wx);
    b[(1_i32, 3_i32)] = (wx + wy);
    b[(2_i32, 3_i32)] = (-(wx) + wy);
    b[(1_i32, 4_i32)] = (wx - wy);
    b[(2_i32, 4_i32)] = (wx - wy);
    b[(1_i32, 5_i32)] = (-(wx) + wy);
    b[(2_i32, 5_i32)] = (wx + wy);
    if (type_ == 1) {
        a[(1_i32, 3_i32)] = ((wx * a[(1_i32, 1_i32)]) + (wy * a[(3_i32, 3_i32)]));
        a[(2_i32, 3_i32)] = (-(wx * a[(2_i32, 2_i32)]) + (wy * a[(3_i32, 3_i32)]));
        a[(1_i32, 4_i32)] = ((wx * a[(1_i32, 1_i32)]) - (wy * a[(4_i32, 4_i32)]));
        a[(2_i32, 4_i32)] = ((wx * a[(2_i32, 2_i32)]) - (wy * a[(4_i32, 4_i32)]));
        a[(1_i32, 5_i32)] = (-(wx * a[(1_i32, 1_i32)]) + (wy * a[(5_i32, 5_i32)]));
        a[(2_i32, 5_i32)] = ((wx * a[(2_i32, 2_i32)]) + (wy * a[(5_i32, 5_i32)]));
    } else if (type_ == 2) {
        a[(1_i32, 3_i32)] = ((lit(2.0) * wx) + wy);
        a[(2_i32, 3_i32)] = wy;
        a[(1_i32, 4_i32)] = -(wy * ((lit(2.0) + alpha) + beta));
        a[(2_i32, 4_i32)] = ((lit(2.0) * wx) - (wy * ((lit(2.0) + alpha) + beta)));
        a[(1_i32, 5_i32)] = (-(lit(2.0) * wx) + (wy * (alpha - beta)));
        a[(2_i32, 5_i32)] = (wy * (alpha - beta));
        a[(1_i32, 1_i32)] = one;
        a[(1_i32, 2_i32)] = -(one);
        a[(2_i32, 1_i32)] = one;
        a[(2_i32, 2_i32)] = a[(1_i32, 1_i32)];
        a[(3_i32, 3_i32)] = one;
        a[(4_i32, 4_i32)] = (one + alpha);
        a[(4_i32, 5_i32)] = (one + beta);
        a[(5_i32, 4_i32)] = -(a[(4_i32, 5_i32)]);
        a[(5_i32, 5_i32)] = a[(4_i32, 4_i32)];
    }
    if (type_ == 1) {
        s[1_i32] = (one
            / ((one + ((lit(3.0) * wy) * wy)) / (one + (a[(1_i32, 1_i32)] * a[(1_i32, 1_i32)])))
                .sqrt());
        s[2_i32] = (one
            / ((one + ((lit(3.0) * wy) * wy)) / (one + (a[(2_i32, 2_i32)] * a[(2_i32, 2_i32)])))
                .sqrt());
        s[3_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx)) / (one + (a[(3_i32, 3_i32)] * a[(3_i32, 3_i32)])))
                .sqrt());
        s[4_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx)) / (one + (a[(4_i32, 4_i32)] * a[(4_i32, 4_i32)])))
                .sqrt());
        s[5_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx)) / (one + (a[(5_i32, 5_i32)] * a[(5_i32, 5_i32)])))
                .sqrt());
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (4)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (4)),
                ),
            );
            slakf2(1, 4, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (9 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (9 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (10 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (10 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (40).max(1);
            let mut w6_ = vwin(work, (11 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = sgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                8,
                8,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (9 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (10 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (11 - 1), w6_n, &w6_, &w6_o);
        }
        dif[1_i32] = work[8_i32];
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (1)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (1)),
                ),
            );
            slakf2(4, 1, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (9 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (9 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (10 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (10 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (40).max(1);
            let mut w6_ = vwin(work, (11 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = sgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                8,
                8,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (9 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (10 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (11 - 1), w6_n, &w6_, &w6_o);
        }
        dif[5_i32] = work[8_i32];
    } else if (type_ == 2) {
        s[1_i32] = (one / ((one / lit(3.0)) + (wy * wy)).sqrt());
        s[2_i32] = s[1_i32];
        s[3_i32] = (one / ((one / lit(2.0)) + (wx * wx)).sqrt());
        s[4_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx))
                / ((one + ((one + alpha) * (one + alpha))) + ((one + beta) * (one + beta))))
                .sqrt());
        s[5_i32] = s[4_i32];
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (3 - 1 + (3 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (3 - 1 + (3 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (3)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (3 - 1 + (3 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (3 - 1 + (3 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (3)),
                ),
            );
            slakf2(2, 3, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (13 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (13 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (14 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (14 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (60).max(1);
            let mut w6_ = vwin(work, (15 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = sgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                12,
                12,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (13 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (14 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (15 - 1), w6_n, &w6_, &w6_o);
        }
        dif[1_i32] = work[12_i32];
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (4 - 1 + (4 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (4 - 1 + (4 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (2)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (4 - 1 + (4 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (4 - 1 + (4 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (2)),
                ),
            );
            slakf2(3, 2, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (13 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (13 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (14 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (14 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (60).max(1);
            let mut w6_ = vwin(work, (15 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = sgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                12,
                12,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (13 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (14 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (15 - 1), w6_n, &w6_, &w6_o);
        }
        dif[5_i32] = work[12_i32];
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dlatm6`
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
pub fn dlatm6(
    type_: i32,
    n: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut y: &mut Fa<f64>,
    ldy: i32,
    alpha: f64,
    beta: f64,
    wx: f64,
    wy: f64,
    mut s: &mut Fa<f64>,
    mut dif: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut info: i32 = 0;
    let mut j: i32 = 0;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; (100) as usize], &[(100) as usize]);
    let work = &mut work_s;
    let mut z_s: Fa<f64> = FortranArray::new(
        &vec![zero; ((12) * (12)) as usize],
        &[(12) as usize, (12) as usize],
    );
    let z = &mut z_s;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (i == j) {
                        a[(i, i)] = (fr(i) + alpha);
                        b[(i, i)] = one;
                    } else {
                        a[(i, j)] = zero;
                        b[(i, j)] = zero;
                    }

                    j += st_;
                }
            }

            i += st_;
        }
    }
    {
        dlacpy(None, n, n, b, lda, y, ldy);
    }
    y[(3_i32, 1_i32)] = -(wy);
    y[(4_i32, 1_i32)] = wy;
    y[(5_i32, 1_i32)] = -(wy);
    y[(3_i32, 2_i32)] = -(wy);
    y[(4_i32, 2_i32)] = wy;
    y[(5_i32, 2_i32)] = -(wy);
    {
        dlacpy(None, n, n, b, lda, x, ldx);
    }
    x[(1_i32, 3_i32)] = -(wx);
    x[(1_i32, 4_i32)] = -(wx);
    x[(1_i32, 5_i32)] = wx;
    x[(2_i32, 3_i32)] = wx;
    x[(2_i32, 4_i32)] = -(wx);
    x[(2_i32, 5_i32)] = -(wx);
    b[(1_i32, 3_i32)] = (wx + wy);
    b[(2_i32, 3_i32)] = (-(wx) + wy);
    b[(1_i32, 4_i32)] = (wx - wy);
    b[(2_i32, 4_i32)] = (wx - wy);
    b[(1_i32, 5_i32)] = (-(wx) + wy);
    b[(2_i32, 5_i32)] = (wx + wy);
    if (type_ == 1) {
        a[(1_i32, 3_i32)] = ((wx * a[(1_i32, 1_i32)]) + (wy * a[(3_i32, 3_i32)]));
        a[(2_i32, 3_i32)] = (-(wx * a[(2_i32, 2_i32)]) + (wy * a[(3_i32, 3_i32)]));
        a[(1_i32, 4_i32)] = ((wx * a[(1_i32, 1_i32)]) - (wy * a[(4_i32, 4_i32)]));
        a[(2_i32, 4_i32)] = ((wx * a[(2_i32, 2_i32)]) - (wy * a[(4_i32, 4_i32)]));
        a[(1_i32, 5_i32)] = (-(wx * a[(1_i32, 1_i32)]) + (wy * a[(5_i32, 5_i32)]));
        a[(2_i32, 5_i32)] = ((wx * a[(2_i32, 2_i32)]) + (wy * a[(5_i32, 5_i32)]));
    } else if (type_ == 2) {
        a[(1_i32, 3_i32)] = ((lit(2.0) * wx) + wy);
        a[(2_i32, 3_i32)] = wy;
        a[(1_i32, 4_i32)] = -(wy * ((lit(2.0) + alpha) + beta));
        a[(2_i32, 4_i32)] = ((lit(2.0) * wx) - (wy * ((lit(2.0) + alpha) + beta)));
        a[(1_i32, 5_i32)] = (-(lit(2.0) * wx) + (wy * (alpha - beta)));
        a[(2_i32, 5_i32)] = (wy * (alpha - beta));
        a[(1_i32, 1_i32)] = one;
        a[(1_i32, 2_i32)] = -(one);
        a[(2_i32, 1_i32)] = one;
        a[(2_i32, 2_i32)] = a[(1_i32, 1_i32)];
        a[(3_i32, 3_i32)] = one;
        a[(4_i32, 4_i32)] = (one + alpha);
        a[(4_i32, 5_i32)] = (one + beta);
        a[(5_i32, 4_i32)] = -(a[(4_i32, 5_i32)]);
        a[(5_i32, 5_i32)] = a[(4_i32, 4_i32)];
    }
    if (type_ == 1) {
        s[1_i32] = (one
            / ((one + ((lit(3.0) * wy) * wy)) / (one + (a[(1_i32, 1_i32)] * a[(1_i32, 1_i32)])))
                .sqrt());
        s[2_i32] = (one
            / ((one + ((lit(3.0) * wy) * wy)) / (one + (a[(2_i32, 2_i32)] * a[(2_i32, 2_i32)])))
                .sqrt());
        s[3_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx)) / (one + (a[(3_i32, 3_i32)] * a[(3_i32, 3_i32)])))
                .sqrt());
        s[4_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx)) / (one + (a[(4_i32, 4_i32)] * a[(4_i32, 4_i32)])))
                .sqrt());
        s[5_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx)) / (one + (a[(5_i32, 5_i32)] * a[(5_i32, 5_i32)])))
                .sqrt());
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (4)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (4)),
                ),
            );
            dlakf2(1, 4, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (9 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (9 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (10 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (10 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (40).max(1);
            let mut w6_ = vwin(work, (11 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = dgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                8,
                8,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (9 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (10 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (11 - 1), w6_n, &w6_, &w6_o);
        }
        dif[1_i32] = work[8_i32];
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (1)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (1)),
                ),
            );
            dlakf2(4, 1, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (9 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (9 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (10 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (10 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (40).max(1);
            let mut w6_ = vwin(work, (11 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = dgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                8,
                8,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (9 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (10 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (11 - 1), w6_n, &w6_, &w6_o);
        }
        dif[5_i32] = work[8_i32];
    } else if (type_ == 2) {
        s[1_i32] = (one / ((one / lit(3.0)) + (wy * wy)).sqrt());
        s[2_i32] = s[1_i32];
        s[3_i32] = (one / ((one / lit(2.0)) + (wx * wx)).sqrt());
        s[4_i32] = (one
            / ((one + ((lit(2.0) * wx) * wx))
                / ((one + ((one + alpha) * (one + alpha))) + ((one + beta) * (one + beta))))
                .sqrt());
        s[5_i32] = s[4_i32];
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (3 - 1 + (3 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (3 - 1 + (3 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (3)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (3 - 1 + (3 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (3 - 1 + (3 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (3)),
                ),
            );
            dlakf2(2, 3, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (13 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (13 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (14 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (14 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (60).max(1);
            let mut w6_ = vwin(work, (15 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = dgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                12,
                12,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (13 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (14 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (15 - 1), w6_n, &w6_, &w6_o);
        }
        dif[1_i32] = work[12_i32];
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (4 - 1 + (4 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (4 - 1 + (4 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, (2)),
                ),
            );
            let w4_ld = (lda).max(1);
            let w4_ = mwin(
                b,
                (4 - 1 + (4 - 1) * (b.get_shape()[0] as i32)),
                w4_ld,
                i32::min(
                    ((b.len() as i32 - (4 - 1 + (4 - 1) * (b.get_shape()[0] as i32))).max(1)
                        + w4_ld
                        - 1)
                        / w4_ld,
                    i32::max(1, (2)),
                ),
            );
            dlakf2(3, 2, a, lda, &w2_, b, &w4_, z, 12)?;
        }
        {
            let (w2_ld, w2_c) = (
                (1).max(1),
                (((work.len() as i32 - (13 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w2_ = mwin(work, (13 - 1), w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (1).max(1),
                (((work.len() as i32 - (14 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
            );
            let mut w4_ = mwin(work, (14 - 1), w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (60).max(1);
            let mut w6_ = vwin(work, (15 - 1), w6_n);
            let w6_o = w6_.clone();
            let r_ = dgesvd(
                SvdJob::NoVectors,
                SvdJob::NoVectors,
                12,
                12,
                z,
                12,
                work,
                &mut w2_,
                1,
                &mut w4_,
                1,
                &mut w6_,
            )?;
            info = r_;
            mput_(work, (13 - 1), w2_ld, w2_c, &w2_, &w2_o);
            mput_(work, (14 - 1), w4_ld, w4_c, &w4_, &w4_o);
            vput_(work, (15 - 1), w6_n, &w6_, &w6_o);
        }
        dif[5_i32] = work[12_i32];
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `clatm6`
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
pub fn clatm6(
    type_: i32,
    n: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut y: &mut Fa<Complex<f32>>,
    ldy: i32,
    mut alpha: Complex<f32>,
    mut beta: Complex<f32>,
    mut wx: Complex<f32>,
    mut wy: Complex<f32>,
    mut s: &mut Fa<f32>,
    mut dif: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut info: i32 = 0;
    let mut j: i32 = 0;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; (50) as usize], &[(50) as usize]);
    let rwork = &mut rwork_s;
    let mut work_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (26) as usize], &[(26) as usize]);
    let work = &mut work_s;
    let mut z_s: Fa<Complex<f32>> = FortranArray::new(
        &vec![czero; ((8) * (8)) as usize],
        &[(8) as usize, (8) as usize],
    );
    let z = &mut z_s;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (i == j) {
                        a[(i, i)] = (T::new(fr(i), zero) + alpha);
                        b[(i, i)] = cone;
                    } else {
                        a[(i, j)] = czero;
                        b[(i, j)] = czero;
                    }

                    j += st_;
                }
            }

            i += st_;
        }
    }
    if (type_ == 2) {
        a[(1_i32, 1_i32)] = T::new(one, one);
        a[(2_i32, 2_i32)] = (a[(1_i32, 1_i32)]).conjugate();
        a[(3_i32, 3_i32)] = cone;
        a[(4_i32, 4_i32)] = T::new((cone + alpha).real_part(), (cone + beta).real_part());
        a[(5_i32, 5_i32)] = (a[(4_i32, 4_i32)]).conjugate();
    }
    {
        clacpy(None, n, n, b, lda, y, ldy);
    }
    y[(3_i32, 1_i32)] = neg((wy).conjugate());
    y[(4_i32, 1_i32)] = (wy).conjugate();
    y[(5_i32, 1_i32)] = neg((wy).conjugate());
    y[(3_i32, 2_i32)] = neg((wy).conjugate());
    y[(4_i32, 2_i32)] = (wy).conjugate();
    y[(5_i32, 2_i32)] = neg((wy).conjugate());
    {
        clacpy(None, n, n, b, lda, x, ldx);
    }
    x[(1_i32, 3_i32)] = neg(wx);
    x[(1_i32, 4_i32)] = neg(wx);
    x[(1_i32, 5_i32)] = wx;
    x[(2_i32, 3_i32)] = wx;
    x[(2_i32, 4_i32)] = neg(wx);
    x[(2_i32, 5_i32)] = neg(wx);
    b[(1_i32, 3_i32)] = (wx + wy);
    b[(2_i32, 3_i32)] = (neg(wx) + wy);
    b[(1_i32, 4_i32)] = (wx - wy);
    b[(2_i32, 4_i32)] = (wx - wy);
    b[(1_i32, 5_i32)] = (neg(wx) + wy);
    b[(2_i32, 5_i32)] = (wx + wy);
    a[(1_i32, 3_i32)] = ((wx * a[(1_i32, 1_i32)]) + (wy * a[(3_i32, 3_i32)]));
    a[(2_i32, 3_i32)] = (neg((wx * a[(2_i32, 2_i32)])) + (wy * a[(3_i32, 3_i32)]));
    a[(1_i32, 4_i32)] = ((wx * a[(1_i32, 1_i32)]) - (wy * a[(4_i32, 4_i32)]));
    a[(2_i32, 4_i32)] = ((wx * a[(2_i32, 2_i32)]) - (wy * a[(4_i32, 4_i32)]));
    a[(1_i32, 5_i32)] = (neg((wx * a[(1_i32, 1_i32)])) + (wy * a[(5_i32, 5_i32)]));
    a[(2_i32, 5_i32)] = ((wx * a[(2_i32, 2_i32)]) + (wy * a[(5_i32, 5_i32)]));
    s[1_i32] = (one
        / ((one + ((lit(3.0) * wy.modulus()) * wy.modulus()))
            / (one + (a[(1_i32, 1_i32)].modulus() * a[(1_i32, 1_i32)].modulus())))
        .sqrt());
    s[2_i32] = (one
        / ((one + ((lit(3.0) * wy.modulus()) * wy.modulus()))
            / (one + (a[(2_i32, 2_i32)].modulus() * a[(2_i32, 2_i32)].modulus())))
        .sqrt());
    s[3_i32] = (one
        / ((one + ((lit(2.0) * wx.modulus()) * wx.modulus()))
            / (one + (a[(3_i32, 3_i32)].modulus() * a[(3_i32, 3_i32)].modulus())))
        .sqrt());
    s[4_i32] = (one
        / ((one + ((lit(2.0) * wx.modulus()) * wx.modulus()))
            / (one + (a[(4_i32, 4_i32)].modulus() * a[(4_i32, 4_i32)].modulus())))
        .sqrt());
    s[5_i32] = (one
        / ((one + ((lit(2.0) * wx.modulus()) * wx.modulus()))
            / (one + (a[(5_i32, 5_i32)].modulus() * a[(5_i32, 5_i32)].modulus())))
        .sqrt());
    {
        let w2_ld = (lda).max(1);
        let w2_ = mwin(
            a,
            (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(
                ((a.len() as i32 - (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32))).max(1) + w2_ld
                    - 1)
                    / w2_ld,
                i32::max(1, (4)),
            ),
        );
        let w4_ld = (lda).max(1);
        let w4_ = mwin(
            b,
            (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32)),
            w4_ld,
            i32::min(
                ((b.len() as i32 - (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32))).max(1) + w4_ld
                    - 1)
                    / w4_ld,
                i32::max(1, (4)),
            ),
        );
        clakf2(1, 4, a, lda, &w2_, b, &w4_, z, 8)?;
    }
    {
        let (w2_ld, w2_c) = (
            (1).max(1),
            (((work.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w2_ = mwin(work, 0, w2_ld, w2_c);
        let w2_o = w2_.clone();
        let (w4_ld, w4_c) = (
            (1).max(1),
            (((work.len() as i32 - (2 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w4_ = mwin(work, (2 - 1), w4_ld, w4_c);
        let w4_o = w4_.clone();
        let w6_n = (24).max(1);
        let mut w6_ = vwin(work, (3 - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (rwork.len() as i32 - (9 - 1)).max(1);
        let mut w8_ = vwin(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
        );
        let w8_o = w8_.clone();
        let r_ = cgesvd(
            SvdJob::NoVectors,
            SvdJob::NoVectors,
            8,
            8,
            z,
            8,
            rwork,
            &mut w2_,
            1,
            &mut w4_,
            1,
            &mut w6_,
            &mut w8_,
        )?;
        info = r_;
        mput_(work, 0, w2_ld, w2_c, &w2_, &w2_o);
        mput_(work, (2 - 1), w4_ld, w4_c, &w4_, &w4_o);
        vput_(work, (3 - 1), w6_n, &w6_, &w6_o);
        vput_(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
            &w8_,
            &w8_o,
        );
    }
    dif[1_i32] = rwork[8_i32];
    {
        let w2_ld = (lda).max(1);
        let w2_ = mwin(
            a,
            (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(
                ((a.len() as i32 - (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32))).max(1) + w2_ld
                    - 1)
                    / w2_ld,
                i32::max(1, (1)),
            ),
        );
        let w4_ld = (lda).max(1);
        let w4_ = mwin(
            b,
            (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32)),
            w4_ld,
            i32::min(
                ((b.len() as i32 - (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32))).max(1) + w4_ld
                    - 1)
                    / w4_ld,
                i32::max(1, (1)),
            ),
        );
        clakf2(4, 1, a, lda, &w2_, b, &w4_, z, 8)?;
    }
    {
        let (w2_ld, w2_c) = (
            (1).max(1),
            (((work.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w2_ = mwin(work, 0, w2_ld, w2_c);
        let w2_o = w2_.clone();
        let (w4_ld, w4_c) = (
            (1).max(1),
            (((work.len() as i32 - (2 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w4_ = mwin(work, (2 - 1), w4_ld, w4_c);
        let w4_o = w4_.clone();
        let w6_n = (24).max(1);
        let mut w6_ = vwin(work, (3 - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (rwork.len() as i32 - (9 - 1)).max(1);
        let mut w8_ = vwin(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
        );
        let w8_o = w8_.clone();
        let r_ = cgesvd(
            SvdJob::NoVectors,
            SvdJob::NoVectors,
            8,
            8,
            z,
            8,
            rwork,
            &mut w2_,
            1,
            &mut w4_,
            1,
            &mut w6_,
            &mut w8_,
        )?;
        info = r_;
        mput_(work, 0, w2_ld, w2_c, &w2_, &w2_o);
        mput_(work, (2 - 1), w4_ld, w4_c, &w4_, &w4_o);
        vput_(work, (3 - 1), w6_n, &w6_, &w6_o);
        vput_(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
            &w8_,
            &w8_o,
        );
    }
    dif[5_i32] = rwork[8_i32];
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlatm6`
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
pub fn zlatm6(
    type_: i32,
    n: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut y: &mut Fa<Complex<f64>>,
    ldy: i32,
    mut alpha: Complex<f64>,
    mut beta: Complex<f64>,
    mut wx: Complex<f64>,
    mut wy: Complex<f64>,
    mut s: &mut Fa<f64>,
    mut dif: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut i: i32 = 0;
    let mut info: i32 = 0;
    let mut j: i32 = 0;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; (50) as usize], &[(50) as usize]);
    let rwork = &mut rwork_s;
    let mut work_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (26) as usize], &[(26) as usize]);
    let work = &mut work_s;
    let mut z_s: Fa<Complex<f64>> = FortranArray::new(
        &vec![czero; ((8) * (8)) as usize],
        &[(8) as usize, (8) as usize],
    );
    let z = &mut z_s;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if (i == j) {
                        a[(i, i)] = (T::new(fr(i), zero) + alpha);
                        b[(i, i)] = cone;
                    } else {
                        a[(i, j)] = czero;
                        b[(i, j)] = czero;
                    }

                    j += st_;
                }
            }

            i += st_;
        }
    }
    if (type_ == 2) {
        a[(1_i32, 1_i32)] = T::new(one, one);
        a[(2_i32, 2_i32)] = (a[(1_i32, 1_i32)]).conjugate();
        a[(3_i32, 3_i32)] = cone;
        a[(4_i32, 4_i32)] = T::new((cone + alpha).real_part(), (cone + beta).real_part());
        a[(5_i32, 5_i32)] = (a[(4_i32, 4_i32)]).conjugate();
    }
    {
        zlacpy(None, n, n, b, lda, y, ldy);
    }
    y[(3_i32, 1_i32)] = neg((wy).conjugate());
    y[(4_i32, 1_i32)] = (wy).conjugate();
    y[(5_i32, 1_i32)] = neg((wy).conjugate());
    y[(3_i32, 2_i32)] = neg((wy).conjugate());
    y[(4_i32, 2_i32)] = (wy).conjugate();
    y[(5_i32, 2_i32)] = neg((wy).conjugate());
    {
        zlacpy(None, n, n, b, lda, x, ldx);
    }
    x[(1_i32, 3_i32)] = neg(wx);
    x[(1_i32, 4_i32)] = neg(wx);
    x[(1_i32, 5_i32)] = wx;
    x[(2_i32, 3_i32)] = wx;
    x[(2_i32, 4_i32)] = neg(wx);
    x[(2_i32, 5_i32)] = neg(wx);
    b[(1_i32, 3_i32)] = (wx + wy);
    b[(2_i32, 3_i32)] = (neg(wx) + wy);
    b[(1_i32, 4_i32)] = (wx - wy);
    b[(2_i32, 4_i32)] = (wx - wy);
    b[(1_i32, 5_i32)] = (neg(wx) + wy);
    b[(2_i32, 5_i32)] = (wx + wy);
    a[(1_i32, 3_i32)] = ((wx * a[(1_i32, 1_i32)]) + (wy * a[(3_i32, 3_i32)]));
    a[(2_i32, 3_i32)] = (neg((wx * a[(2_i32, 2_i32)])) + (wy * a[(3_i32, 3_i32)]));
    a[(1_i32, 4_i32)] = ((wx * a[(1_i32, 1_i32)]) - (wy * a[(4_i32, 4_i32)]));
    a[(2_i32, 4_i32)] = ((wx * a[(2_i32, 2_i32)]) - (wy * a[(4_i32, 4_i32)]));
    a[(1_i32, 5_i32)] = (neg((wx * a[(1_i32, 1_i32)])) + (wy * a[(5_i32, 5_i32)]));
    a[(2_i32, 5_i32)] = ((wx * a[(2_i32, 2_i32)]) + (wy * a[(5_i32, 5_i32)]));
    s[1_i32] = (one
        / ((one + ((lit(3.0) * wy.modulus()) * wy.modulus()))
            / (one + (a[(1_i32, 1_i32)].modulus() * a[(1_i32, 1_i32)].modulus())))
        .sqrt());
    s[2_i32] = (one
        / ((one + ((lit(3.0) * wy.modulus()) * wy.modulus()))
            / (one + (a[(2_i32, 2_i32)].modulus() * a[(2_i32, 2_i32)].modulus())))
        .sqrt());
    s[3_i32] = (one
        / ((one + ((lit(2.0) * wx.modulus()) * wx.modulus()))
            / (one + (a[(3_i32, 3_i32)].modulus() * a[(3_i32, 3_i32)].modulus())))
        .sqrt());
    s[4_i32] = (one
        / ((one + ((lit(2.0) * wx.modulus()) * wx.modulus()))
            / (one + (a[(4_i32, 4_i32)].modulus() * a[(4_i32, 4_i32)].modulus())))
        .sqrt());
    s[5_i32] = (one
        / ((one + ((lit(2.0) * wx.modulus()) * wx.modulus()))
            / (one + (a[(5_i32, 5_i32)].modulus() * a[(5_i32, 5_i32)].modulus())))
        .sqrt());
    {
        let w2_ld = (lda).max(1);
        let w2_ = mwin(
            a,
            (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(
                ((a.len() as i32 - (2 - 1 + (2 - 1) * (a.get_shape()[0] as i32))).max(1) + w2_ld
                    - 1)
                    / w2_ld,
                i32::max(1, (4)),
            ),
        );
        let w4_ld = (lda).max(1);
        let w4_ = mwin(
            b,
            (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32)),
            w4_ld,
            i32::min(
                ((b.len() as i32 - (2 - 1 + (2 - 1) * (b.get_shape()[0] as i32))).max(1) + w4_ld
                    - 1)
                    / w4_ld,
                i32::max(1, (4)),
            ),
        );
        zlakf2(1, 4, a, lda, &w2_, b, &w4_, z, 8)?;
    }
    {
        let (w2_ld, w2_c) = (
            (1).max(1),
            (((work.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w2_ = mwin(work, 0, w2_ld, w2_c);
        let w2_o = w2_.clone();
        let (w4_ld, w4_c) = (
            (1).max(1),
            (((work.len() as i32 - (2 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w4_ = mwin(work, (2 - 1), w4_ld, w4_c);
        let w4_o = w4_.clone();
        let w6_n = (24).max(1);
        let mut w6_ = vwin(work, (3 - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (rwork.len() as i32 - (9 - 1)).max(1);
        let mut w8_ = vwin(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
        );
        let w8_o = w8_.clone();
        let r_ = zgesvd(
            SvdJob::NoVectors,
            SvdJob::NoVectors,
            8,
            8,
            z,
            8,
            rwork,
            &mut w2_,
            1,
            &mut w4_,
            1,
            &mut w6_,
            &mut w8_,
        )?;
        info = r_;
        mput_(work, 0, w2_ld, w2_c, &w2_, &w2_o);
        mput_(work, (2 - 1), w4_ld, w4_c, &w4_, &w4_o);
        vput_(work, (3 - 1), w6_n, &w6_, &w6_o);
        vput_(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
            &w8_,
            &w8_o,
        );
    }
    dif[1_i32] = rwork[8_i32];
    {
        let w2_ld = (lda).max(1);
        let w2_ = mwin(
            a,
            (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32)),
            w2_ld,
            i32::min(
                ((a.len() as i32 - (5 - 1 + (5 - 1) * (a.get_shape()[0] as i32))).max(1) + w2_ld
                    - 1)
                    / w2_ld,
                i32::max(1, (1)),
            ),
        );
        let w4_ld = (lda).max(1);
        let w4_ = mwin(
            b,
            (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32)),
            w4_ld,
            i32::min(
                ((b.len() as i32 - (5 - 1 + (5 - 1) * (b.get_shape()[0] as i32))).max(1) + w4_ld
                    - 1)
                    / w4_ld,
                i32::max(1, (1)),
            ),
        );
        zlakf2(4, 1, a, lda, &w2_, b, &w4_, z, 8)?;
    }
    {
        let (w2_ld, w2_c) = (
            (1).max(1),
            (((work.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w2_ = mwin(work, 0, w2_ld, w2_c);
        let w2_o = w2_.clone();
        let (w4_ld, w4_c) = (
            (1).max(1),
            (((work.len() as i32 - (2 - 1)).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
        );
        let mut w4_ = mwin(work, (2 - 1), w4_ld, w4_c);
        let w4_o = w4_.clone();
        let w6_n = (24).max(1);
        let mut w6_ = vwin(work, (3 - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (rwork.len() as i32 - (9 - 1)).max(1);
        let mut w8_ = vwin(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
        );
        let w8_o = w8_.clone();
        let r_ = zgesvd(
            SvdJob::NoVectors,
            SvdJob::NoVectors,
            8,
            8,
            z,
            8,
            rwork,
            &mut w2_,
            1,
            &mut w4_,
            1,
            &mut w6_,
            &mut w8_,
        )?;
        info = r_;
        mput_(work, 0, w2_ld, w2_c, &w2_, &w2_o);
        mput_(work, (2 - 1), w4_ld, w4_c, &w4_, &w4_o);
        vput_(work, (3 - 1), w6_n, &w6_, &w6_o);
        vput_(
            rwork,
            (9 - 1),
            i32::min(w8_n, i32::max(1, 5 * i32::min((8), (8)))),
            &w8_,
            &w8_o,
        );
    }
    dif[5_i32] = rwork[8_i32];
    {
        return Ok(());
    }

    Ok(())
}
