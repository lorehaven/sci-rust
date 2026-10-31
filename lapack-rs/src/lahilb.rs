//! Generates a scaled Hilbert matrix and its right-hand side with a known exact solution.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLAHILB generates an N by N scaled Hilbert matrix in A along with
//! NRHS right-hand sides in B and solutions in X such that A*X=B.
//!
//! The Hilbert matrix is scaled by M = LCM(1, 2, ..., 2*N-1) so that all
//! entries are integers.  The right-hand sides are the first NRHS
//! columns of M * the identity matrix, and the solutions are the
//! first NRHS columns of the inverse Hilbert matrix.
//!
//! The condition number of the Hilbert matrix grows exponentially with
//! its size, roughly as O(e ** (3.5*N)).  Additionally, the inverse
//! Hilbert matrices beyond a relatively small dimension cannot be
//! generated exactly without extra precision.  Precision is exhausted
//! when the largest entry in the inverse Hilbert matrix is greater than
//! 2 to the power of the number of bits in the fraction of the data type
//! used plus one, which is 24 for single precision.
//!
//! In single, the generated solution is exact for N <= 6 and has
//! small componentwise error for 7 <= N <= 11.
//!
//! # Arguments
//! - `n`: `[in]`
//!   Type: INTEGER
//!   The dimension of the matrix A.
//! - `nrhs`: `[in]`
//!   Type: INTEGER
//!   The requested number of right-hand sides.
//! - `a`: `[out]`
//!   Type: REAL array, dimension (LDA, N)
//!   The generated scaled Hilbert matrix.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of the array A.  LDA >= N.
//! - `x`: `[out]`
//!   Type: REAL array, dimension (LDX, NRHS)
//!   The generated exact solutions.  Currently, the first NRHS
//!   columns of the inverse Hilbert matrix.
//! - `ldx`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of the array X.  LDX >= N.
//! - `b`: `[out]`
//!   Type: REAL array, dimension (LDB, NRHS)
//!   The generated right-hand sides.  Currently, the first NRHS
//!   columns of LCM(1, 2, ..., 2*N-1) * the identity matrix.
//! - `ldb`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of the array B.  LDB >= N.
//! - `work`: `[out]`
//!   Type: REAL array, dimension (N)
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).
//!
//! # Returns
//! `Ok(info)`: `0` on success, otherwise the positive `INFO` the reference reports for a failure of one of the generators it calls.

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
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::laset::{dlaset, slaset};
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

/// Real Single Precision implementation of `slahilb`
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
pub fn slahilb(
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut tm: i32 = 0;
    let mut ti: i32 = 0;
    let mut r_: i32 = 0;
    let mut m: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    info = 0;
    if ((n < 0) || (n > 11)) {
        info = -(1);
    } else if (nrhs < 0) {
        info = -(2);
    } else if (lda < n) {
        info = -(4);
    } else if (ldx < n) {
        info = -(6);
    } else if (ldb < n) {
        info = -(8);
    }
    if (info < 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    if (n > 6) {
        info = 1;
    }
    m = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, ((2 * n) - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            tm = m;
            ti = i;
            r_ = (tm % ti);
            while (r_ != 0) {
                tm = ti;
                ti = r_;
                r_ = (tm % ti);
            }
            m = ((m / ti) * i);
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = (fr(m) / fr(((i + j) - 1)));
                    i += st_;
                }
            }
            j += st_;
        }
    }
    {
        slaset(None, n, nrhs, zero, fr(m), b, ldb);
    }
    work[1_i32] = fr(n);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            work[j] = ((((work[(j - 1)] / fr((j - 1))) * fr(((j - 1) - n))) / fr((j - 1)))
                * fr(((n + j) - 1)));
            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    x[(i, j)] = ((work[i] * work[j]) / fr(((i + j) - 1)));
                    i += st_;
                }
            }
            j += st_;
        }
    }

    Ok(info)
}

/// Real Double Precision implementation of `dlahilb`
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
pub fn dlahilb(
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut tm: i32 = 0;
    let mut ti: i32 = 0;
    let mut r_: i32 = 0;
    let mut m: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    info = 0;
    if ((n < 0) || (n > 11)) {
        info = -(1);
    } else if (nrhs < 0) {
        info = -(2);
    } else if (lda < n) {
        info = -(4);
    } else if (ldx < n) {
        info = -(6);
    } else if (ldb < n) {
        info = -(8);
    }
    if (info < 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    }
    if (n > 6) {
        info = 1;
    }
    m = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, ((2 * n) - 1), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            tm = m;
            ti = i;
            r_ = (tm % ti);
            while (r_ != 0) {
                tm = ti;
                ti = r_;
                r_ = (tm % ti);
            }
            m = ((m / ti) * i);
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = (fr(m) / fr(((i + j) - 1)));
                    i += st_;
                }
            }
            j += st_;
        }
    }
    {
        dlaset(None, n, nrhs, zero, fr(m), b, ldb);
    }
    work[1_i32] = fr(n);
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            work[j] = ((((work[(j - 1)] / fr((j - 1))) * fr(((j - 1) - n))) / fr((j - 1)))
                * fr(((n + j) - 1)));
            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    x[(i, j)] = ((work[i] * work[j]) / fr(((i + j) - 1)));
                    i += st_;
                }
            }
            j += st_;
        }
    }

    Ok(info)
}
