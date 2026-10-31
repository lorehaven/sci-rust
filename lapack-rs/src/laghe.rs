//! Generates a Hermitian matrix with given eigenvalues.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! CLAGHE generates a complex hermitian matrix A, by pre- and post-
//! multiplying a real diagonal matrix D with a random unitary matrix:
//! A = U*D*U'. The semi-bandwidth may then be reduced to k by additional
//! unitary transformations.
//!
//! # Arguments
//! - `n`: `[in]`
//!   Type: INTEGER
//!   The order of the matrix A.  N >= 0.
//! - `k`: `[in]`
//!   Type: INTEGER
//!   The number of nonzero subdiagonals within the band of A.
//!   0 <= K <= N-1.
//! - `d`: `[in]`
//!   Type: REAL array, dimension (N)
//!   The diagonal elements of the diagonal matrix D.
//! - `a`: `[out]`
//!   Type: COMPLEX array, dimension (LDA,N)
//!   The generated n by n hermitian matrix A (the full matrix is
//!   stored).
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of the array A.  LDA >= N.
//! - `iseed`: `[in,out]`
//!   Type: INTEGER array, dimension (4)
//!   On entry, the seed of the random number generator; the array
//!   elements must be between 0 and 4095, and ISEED(4) must be
//!   odd.
//!   On exit, the seed is updated.
//! - `work`: `[out]`
//!   Type: COMPLEX array, dimension (2*N)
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

use crate::blas::axpy::{caxpy, zaxpy};
use crate::blas::dot::{cdotc, zdotc};
use crate::blas::gemv::{cgemv, zgemv};
use crate::blas::ger::{cgerc, zgerc};
use crate::blas::lsame::lsame;
use crate::blas::nrm2::{dznrm2, scnrm2};
use crate::blas::scal::{cscal, zscal};
use crate::blas::symv::{chemv, zhemv};
use crate::blas::syr2::{cher2, zher2};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::larnv::{clarnv, zlarnv};
use crate::options::*;

use crate::helpers::seed::larnv_seed;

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

/// Complex Single Precision implementation of `claghe`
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
pub fn claghe(
    n: i32,
    k: i32,
    d: &Fa<f32>,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut iseed: &mut Fa<i32>,
    mut work: &mut Fa<Complex<f32>>,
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
    let mut wn: f32 = zero;
    let mut alpha: Complex<f32> = czero;
    let mut tau: Complex<f32> = czero;
    let mut wa: Complex<f32> = czero;
    let mut wb: Complex<f32> = czero;
    info = 0;
    if (n < 0) {
        info = -(1);
    } else if ((k < 0) || (k > (n - 1))) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(5);
    }
    if (info < 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            a[(i, i)] = T::from_real(d[i]);

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), 1, -(1));
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                larnv_seed(clarnv, 3, iseed, ((n - i) + 1), work);
            }
            wn = {
                let w2_ = vwin(
                    work,
                    0,
                    i32::min(
                        work.len() as i32 - 0,
                        i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = scnrm2(((n - i) + 1), &w2_, 1);
                r_
            };
            if (T::from_real(wn) == czero) {
                wa = czero;
                tau = czero;
            } else {
                if (work[1_i32].modulus() == zero) {
                    wa = T::new(wn, zero);
                } else {
                    wa = (T::from_real((wn / work[1_i32].modulus())) * work[1_i32]);
                }
                wb = (work[1_i32] + wa);
                {
                    let w2_n = (1 + (((n - i) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((n - i) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    cscal((n - i), cone.fortran_div(wb), &mut w2_, 1);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((n - i) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                work[1_i32] = cone;
                tau = T::from_real((wb.fortran_div(wa)).real_part());
            }
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, ((n - i) + 1)),
                    ),
                );
                let w4_n = (1 + ((((n - i) + 1) - 1) * i32::abs((1)))).max(1);
                let mut w4_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(w4_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                );
                let w4_o = w4_.clone();
                chemv(
                    Uplo::Lower,
                    ((n - i) + 1),
                    tau,
                    &w2_,
                    lda,
                    work,
                    1,
                    czero,
                    &mut w4_,
                    1,
                )?;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w4_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                    &w4_,
                    &w4_o,
                );
            }
            alpha = neg(((T::new(lit(0.5), lit(0.0)) * tau) * {
                let w2_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(
                        work.len() as i32 - ((n + 1) - 1),
                        i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = cdotc(((n - i) + 1), &w2_, 1, work, 1);
                r_
            }));
            {
                let w2_n = (1 + ((((n - i) + 1) - 1) * i32::abs((1)))).max(1);
                let mut w2_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                );
                let w2_o = w2_.clone();
                caxpy(((n - i) + 1), alpha, work, 1, &mut w2_, 1);
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let w2_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(
                        work.len() as i32 - ((n + 1) - 1),
                        i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (lda).max(1),
                    (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                        + (lda).max(1)
                        - 1)
                        / (lda).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    a,
                    (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, ((n - i) + 1))),
                );
                let w4_o = w4_.clone();
                cher2(
                    Uplo::Lower,
                    ((n - i) + 1),
                    neg(cone),
                    work,
                    1,
                    &w2_,
                    1,
                    &mut w4_,
                    lda,
                )?;
                mput_(
                    a,
                    (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, ((n - i) + 1))),
                    &w4_,
                    &w4_o,
                );
            }

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((n - 1) - k), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            wn = {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = scnrm2((((n - k) - i) + 1), &w2_, 1);
                r_
            };
            if (T::from_real(wn) == czero) {
                wa = czero;
                tau = czero;
            } else {
                if (a[((k + i), i)].modulus() == zero) {
                    wa = T::new(wn, zero);
                } else {
                    wa = (T::from_real((wn / a[((k + i), i)].modulus())) * a[((k + i), i)]);
                }
                wb = (a[((k + i), i)] + wa);
                {
                    let w2_n = (1 + ((((n - k) - i) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (((k + i) + 1) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + (((n - k) - i) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    cscal(((n - k) - i), cone.fortran_div(wb), &mut w2_, 1);
                    vput_(
                        a,
                        (((k + i) + 1) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + (((n - k) - i) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                a[((k + i), i)] = cone;
                tau = T::from_real((wb.fortran_div(wa)).real_part());
            }
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (k - 1)),
                    ),
                );
                let w4_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                cgemv(
                    Trans::ConjugateTranspose,
                    (((n - k) - i) + 1),
                    (k - 1),
                    cone,
                    &w2_,
                    lda,
                    &w4_,
                    1,
                    czero,
                    work,
                    1,
                )?;
            }
            {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (lda).max(1),
                    (((a.len() as i32
                        - ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)))
                        .max(1)
                        + (lda).max(1)
                        - 1)
                        / (lda).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    a,
                    ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (k - 1))),
                );
                let w4_o = w4_.clone();
                cgerc(
                    (((n - k) - i) + 1),
                    (k - 1),
                    neg(tau),
                    &w2_,
                    1,
                    work,
                    1,
                    &mut w4_,
                    lda,
                )?;
                mput_(
                    a,
                    ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (k - 1))),
                    &w4_,
                    &w4_o,
                );
            }
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (((n - k) - i) + 1)),
                    ),
                );
                let w4_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                chemv(
                    Uplo::Lower,
                    (((n - k) - i) + 1),
                    tau,
                    &w2_,
                    lda,
                    &w4_,
                    1,
                    czero,
                    work,
                    1,
                )?;
            }
            alpha = neg(((T::new(lit(0.5), lit(0.0)) * tau) * {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = cdotc((((n - k) - i) + 1), work, 1, &w2_, 1);
                r_
            }));
            {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                caxpy((((n - k) - i) + 1), alpha, &w2_, 1, work, 1);
            }
            {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (lda).max(1),
                    (((a.len() as i32
                        - ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)))
                        .max(1)
                        + (lda).max(1)
                        - 1)
                        / (lda).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    a,
                    ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (((n - k) - i) + 1))),
                );
                let w4_o = w4_.clone();
                cher2(
                    Uplo::Lower,
                    (((n - k) - i) + 1),
                    neg(cone),
                    &w2_,
                    1,
                    work,
                    1,
                    &mut w4_,
                    lda,
                )?;
                mput_(
                    a,
                    ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (((n - k) - i) + 1))),
                    &w4_,
                    &w4_o,
                );
            }
            a[((k + i), i)] = neg(wa);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (((k + i) + 1), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    a[(j, i)] = czero;

                    j += st_;
                }
            }

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(j, i)] = (a[(i, j)]).conjugate();

                    i += st_;
                }
            }

            j += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlaghe`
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
pub fn zlaghe(
    n: i32,
    k: i32,
    d: &Fa<f64>,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut iseed: &mut Fa<i32>,
    mut work: &mut Fa<Complex<f64>>,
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
    let mut wn: f64 = zero;
    let mut alpha: Complex<f64> = czero;
    let mut tau: Complex<f64> = czero;
    let mut wa: Complex<f64> = czero;
    let mut wb: Complex<f64> = czero;
    info = 0;
    if (n < 0) {
        info = -(1);
    } else if ((k < 0) || (k > (n - 1))) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(5);
    }
    if (info < 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(i, j)] = czero;

                    i += st_;
                }
            }

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            a[(i, i)] = T::from_real(d[i]);

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((n - 1), 1, -(1));
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                larnv_seed(zlarnv, 3, iseed, ((n - i) + 1), work);
            }
            wn = {
                let w2_ = vwin(
                    work,
                    0,
                    i32::min(
                        work.len() as i32 - 0,
                        i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = dznrm2(((n - i) + 1), &w2_, 1);
                r_
            };
            if (T::from_real(wn) == czero) {
                wa = czero;
                tau = czero;
            } else {
                if (work[1_i32].modulus() == zero) {
                    wa = T::new(wn, zero);
                } else {
                    wa = (T::from_real((wn / work[1_i32].modulus())) * work[1_i32]);
                }
                wb = (work[1_i32] + wa);
                {
                    let w2_n = (1 + (((n - i) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((n - i) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zscal((n - i), cone.fortran_div(wb), &mut w2_, 1);
                    vput_(
                        work,
                        (2 - 1),
                        i32::min(w2_n, i32::max(1, 1 + ((n - i) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                work[1_i32] = cone;
                tau = T::from_real((wb.fortran_div(wa)).real_part());
            }
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, ((n - i) + 1)),
                    ),
                );
                let w4_n = (1 + ((((n - i) + 1) - 1) * i32::abs((1)))).max(1);
                let mut w4_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(w4_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                );
                let w4_o = w4_.clone();
                zhemv(
                    Uplo::Lower,
                    ((n - i) + 1),
                    tau,
                    &w2_,
                    lda,
                    work,
                    1,
                    czero,
                    &mut w4_,
                    1,
                )?;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w4_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                    &w4_,
                    &w4_o,
                );
            }
            alpha = neg(((T::new(lit(0.5), lit(0.0)) * tau) * {
                let w2_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(
                        work.len() as i32 - ((n + 1) - 1),
                        i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = zdotc(((n - i) + 1), &w2_, 1, work, 1);
                r_
            }));
            {
                let w2_n = (1 + ((((n - i) + 1) - 1) * i32::abs((1)))).max(1);
                let mut w2_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                );
                let w2_o = w2_.clone();
                zaxpy(((n - i) + 1), alpha, work, 1, &mut w2_, 1);
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let w2_ = vwin(
                    work,
                    ((n + 1) - 1),
                    i32::min(
                        work.len() as i32 - ((n + 1) - 1),
                        i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (lda).max(1),
                    (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                        + (lda).max(1)
                        - 1)
                        / (lda).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    a,
                    (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, ((n - i) + 1))),
                );
                let w4_o = w4_.clone();
                zher2(
                    Uplo::Lower,
                    ((n - i) + 1),
                    neg(cone),
                    work,
                    1,
                    &w2_,
                    1,
                    &mut w4_,
                    lda,
                )?;
                mput_(
                    a,
                    (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, ((n - i) + 1))),
                    &w4_,
                    &w4_o,
                );
            }

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, ((n - 1) - k), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            wn = {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = dznrm2((((n - k) - i) + 1), &w2_, 1);
                r_
            };
            if (T::from_real(wn) == czero) {
                wa = czero;
                tau = czero;
            } else {
                if (a[((k + i), i)].modulus() == zero) {
                    wa = T::new(wn, zero);
                } else {
                    wa = (T::from_real((wn / a[((k + i), i)].modulus())) * a[((k + i), i)]);
                }
                wb = (a[((k + i), i)] + wa);
                {
                    let w2_n = (1 + ((((n - k) - i) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (((k + i) + 1) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + (((n - k) - i) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zscal(((n - k) - i), cone.fortran_div(wb), &mut w2_, 1);
                    vput_(
                        a,
                        (((k + i) + 1) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + (((n - k) - i) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
                a[((k + i), i)] = cone;
                tau = T::from_real((wb.fortran_div(wa)).real_part());
            }
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (k - 1)),
                    ),
                );
                let w4_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                zgemv(
                    Trans::ConjugateTranspose,
                    (((n - k) - i) + 1),
                    (k - 1),
                    cone,
                    &w2_,
                    lda,
                    &w4_,
                    1,
                    czero,
                    work,
                    1,
                )?;
            }
            {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (lda).max(1),
                    (((a.len() as i32
                        - ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)))
                        .max(1)
                        + (lda).max(1)
                        - 1)
                        / (lda).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    a,
                    ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (k - 1))),
                );
                let w4_o = w4_.clone();
                zgerc(
                    (((n - k) - i) + 1),
                    (k - 1),
                    neg(tau),
                    &w2_,
                    1,
                    work,
                    1,
                    &mut w4_,
                    lda,
                )?;
                mput_(
                    a,
                    ((k + i) - 1 + ((i + 1) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (k - 1))),
                    &w4_,
                    &w4_o,
                );
            }
            {
                let w2_ld = (lda).max(1);
                let w2_ = mwin(
                    a,
                    ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(
                        ((a.len() as i32
                            - ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + w2_ld
                            - 1)
                            / w2_ld,
                        i32::max(1, (((n - k) - i) + 1)),
                    ),
                );
                let w4_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                zhemv(
                    Uplo::Lower,
                    (((n - k) - i) + 1),
                    tau,
                    &w2_,
                    lda,
                    &w4_,
                    1,
                    czero,
                    work,
                    1,
                )?;
            }
            alpha = neg(((T::new(lit(0.5), lit(0.0)) * tau) * {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = zdotc((((n - k) - i) + 1), work, 1, &w2_, 1);
                r_
            }));
            {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                zaxpy((((n - k) - i) + 1), alpha, &w2_, 1, work, 1);
            }
            {
                let w2_ = vwin(
                    a,
                    ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                    i32::min(
                        a.len() as i32 - ((k + i) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((((n - k) - i) + 1) - 1) * i32::abs((1))),
                    ),
                );
                let (w4_ld, w4_c) = (
                    (lda).max(1),
                    (((a.len() as i32
                        - ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)))
                        .max(1)
                        + (lda).max(1)
                        - 1)
                        / (lda).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(
                    a,
                    ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (((n - k) - i) + 1))),
                );
                let w4_o = w4_.clone();
                zher2(
                    Uplo::Lower,
                    (((n - k) - i) + 1),
                    neg(cone),
                    &w2_,
                    1,
                    work,
                    1,
                    &mut w4_,
                    lda,
                )?;
                mput_(
                    a,
                    ((k + i) - 1 + ((k + i) - 1) * (a.get_shape()[0] as i32)),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (((n - k) - i) + 1))),
                    &w4_,
                    &w4_o,
                );
            }
            a[((k + i), i)] = neg(wa);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (((k + i) + 1), n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    a[(j, i)] = czero;

                    j += st_;
                }
            }

            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((j + 1), n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    a[(j, i)] = (a[(i, j)]).conjugate();

                    i += st_;
                }
            }

            j += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
