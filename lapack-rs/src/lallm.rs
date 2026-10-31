//! Triangular products `L*L^H` / `U^H*U`: `lall2`, `lallm_blocked`, `lallm_recursive`, `lallm`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the product `L * L^H` (`uplo = Lower`) or `U^H * U` (`uplo = Upper`) of a triangular factor stored in `A`, overwriting the factor with the corresponding triangle of the result; the other triangle is not referenced. The mirror image of `lauum`: `lall2` is the unblocked kernel, `lallm_blocked` and `lallm_recursive` the two level-3 algorithms, and `lallm` the driver (which uses the recursive one).
//!
//! # Arguments
//! - `uplo`: Which triangle of `a` holds the factor.
//! - `n`: The order of the factor. `n >= 0`.
//! - `a`: `[in,out]` the factor, overwritten by the product (`lda >= max(1, n)`).
//!
//! # Errors
//! `uplo` (1), `n` (2) and `lda` (4).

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
use crate::blas::gemv::{dgemv, sgemv};
use crate::blas::herk::{cherk, zherk};
use crate::blas::lsame::lsame;
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::blas::syrk::{dsyrk, ssyrk};
use crate::blas::trmm::{ctrmm, dtrmm, strmm, ztrmm};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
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

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `slall2`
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
pub fn slall2(uplo: Uplo, n: i32, mut a: &mut Fa<f32>, lda: i32) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut aii: f32 = zero;
    let mut ajj: f32 = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                ajj = a[(j, j)];
                if (j == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                        let mut w2_ = swin(a, 0, n, lda);
                        let w2_o = w2_.clone();
                        sscal(n, ajj, &mut w2_, i32::signum(lda));
                        sput_(a, 0, n, lda, &w2_, &w2_o);
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((n - j) + 1)),
                            ),
                        );
                        let w4_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(
                                a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n =
                            (1 + ((imax((j - 1), ((n - j) + 1)) - 1) * i32::abs((lda)))).max(1);
                        let mut w6_ = swin(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            ((n - j) + 1),
                            lda,
                        );
                        let w6_o = w6_.clone();
                        sgemv(
                            Trans::Transpose,
                            (j - 1),
                            ((n - j) + 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            1,
                            ajj,
                            &mut w6_,
                            i32::signum(lda),
                        )?;
                        sput_(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            ((n - j) + 1),
                            lda,
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                j += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                aii = a[(i, i)];
                if (i == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        sscal(n, aii, &mut w2_, 1);
                        vput_(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (i - 1)),
                            ),
                        );
                        let w4_ = swin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            (i - 1),
                            lda,
                        );
                        let w6_n =
                            (1 + ((imax(((n - i) + 1), (i - 1)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w6_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        sgemv(
                            Trans::NoTranspose,
                            ((n - i) + 1),
                            (i - 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            i32::signum(lda),
                            aii,
                            &mut w6_,
                            1,
                        )?;
                        vput_(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w6_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }

    Ok(())
}

/// Real Double Precision implementation of `dlall2`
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
pub fn dlall2(uplo: Uplo, n: i32, mut a: &mut Fa<f64>, lda: i32) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut aii: f64 = zero;
    let mut ajj: f64 = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                ajj = a[(j, j)];
                if (j == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                        let mut w2_ = swin(a, 0, n, lda);
                        let w2_o = w2_.clone();
                        dscal(n, ajj, &mut w2_, i32::signum(lda));
                        sput_(a, 0, n, lda, &w2_, &w2_o);
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((n - j) + 1)),
                            ),
                        );
                        let w4_ = vwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            i32::min(
                                a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                            ),
                        );
                        let w6_n =
                            (1 + ((imax((j - 1), ((n - j) + 1)) - 1) * i32::abs((lda)))).max(1);
                        let mut w6_ = swin(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            ((n - j) + 1),
                            lda,
                        );
                        let w6_o = w6_.clone();
                        dgemv(
                            Trans::Transpose,
                            (j - 1),
                            ((n - j) + 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            1,
                            ajj,
                            &mut w6_,
                            i32::signum(lda),
                        )?;
                        sput_(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            ((n - j) + 1),
                            lda,
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                j += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                aii = a[(i, i)];
                if (i == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        dscal(n, aii, &mut w2_, 1);
                        vput_(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (i - 1)),
                            ),
                        );
                        let w4_ = swin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            (i - 1),
                            lda,
                        );
                        let w6_n =
                            (1 + ((imax(((n - i) + 1), (i - 1)) - 1) * i32::abs((1)))).max(1);
                        let mut w6_ = vwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w6_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                        );
                        let w6_o = w6_.clone();
                        dgemv(
                            Trans::NoTranspose,
                            ((n - i) + 1),
                            (i - 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            i32::signum(lda),
                            aii,
                            &mut w6_,
                            1,
                        )?;
                        vput_(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::min(w6_n, i32::max(1, 1 + (((n - i) + 1) - 1) * i32::abs((1)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }

    Ok(())
}

/// Complex Single Precision implementation of `clall2`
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
pub fn clall2(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f32>>, lda: i32) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut aii: Complex<f32> = czero;
    let mut ajj: Complex<f32> = czero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                ajj = (a[(j, j)]).conjugate();
                if (j == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                        let mut w2_ = swin(a, 0, n, lda);
                        let w2_o = w2_.clone();
                        cscal(n, ajj, &mut w2_, i32::signum(lda));
                        sput_(a, 0, n, lda, &w2_, &w2_o);
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((1), (j - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max(((n - j) + 1), (j - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (j - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - j) + 1))),
                        );
                        let w6_o = w6_.clone();
                        cgemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            1,
                            ((n - j) + 1),
                            (j - 1),
                            T::from_real(one),
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            ajj,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - j) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                a[(j, j)] = T::from_real((a[(j, j)]).real_part());
                j += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                aii = (a[(i, i)]).conjugate();
                if (i == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        cscal(n, aii, &mut w2_, 1);
                        vput_(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - i) + 1), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((1), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (1))),
                        );
                        let w6_o = w6_.clone();
                        cgemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            ((n - i) + 1),
                            1,
                            (i - 1),
                            T::from_real(one),
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            aii,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                a[(i, i)] = T::from_real((a[(i, i)]).real_part());
                i += st_;
            }
        }
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlall2`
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
pub fn zlall2(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f64>>, lda: i32) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut aii: Complex<f64> = czero;
    let mut ajj: Complex<f64> = czero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                ajj = (a[(j, j)]).conjugate();
                if (j == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                        let mut w2_ = swin(a, 0, n, lda);
                        let w2_o = w2_.clone();
                        zscal(n, ajj, &mut w2_, i32::signum(lda));
                        sput_(a, 0, n, lda, &w2_, &w2_o);
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((1), (j - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max(((n - j) + 1), (j - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (j - 1 + (j - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - j) + 1))),
                        );
                        let w6_o = w6_.clone();
                        zgemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            1,
                            ((n - j) + 1),
                            (j - 1),
                            T::from_real(one),
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            ajj,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (j - 1 + (j - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - j) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                a[(j, j)] = T::from_real((a[(j, j)]).real_part());
                j += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                aii = (a[(i, i)]).conjugate();
                if (i == 1) {
                    {
                        let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zscal(n, aii, &mut w2_, 1);
                        vput_(
                            a,
                            0,
                            i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                } else {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - i) + 1), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((1), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (1))),
                        );
                        let w6_o = w6_.clone();
                        zgemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            ((n - i) + 1),
                            1,
                            (i - 1),
                            T::from_real(one),
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            aii,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                a[(i, i)] = T::from_real((a[(i, i)]).real_part());
                i += st_;
            }
        }
    }

    Ok(())
}

/// Real Single Precision implementation of `slallm_blocked`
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
pub fn slallm_blocked(uplo: Uplo, n: i32, mut a: &mut Fa<f32>, lda: i32) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut ib: i32 = 0;
    let mut nb: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    nb = ilaenv(
        1,
        "SLALLM_BLOCKED",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if ((nb <= 1) || (nb >= n)) {
        {
            slall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / nb);
    ki = ((nb * k) + 1);
    ib = ((n - ki) + 1);
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), ((n - (i + ib)) + 1))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w4_o = w4_.clone();
                        strmm(
                            Side::Left,
                            Uplo::Upper,
                            Trans::Transpose,
                            Diag::NonUnit,
                            ib,
                            ((n - (i + ib)) + 1),
                            one,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32
                                    - (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w6_o = w6_.clone();
                        sgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            ib,
                            ((n - (i + ib)) + 1),
                            (i - 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            one,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    slall2(Uplo::Upper, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    ssyrk(
                        Uplo::Upper,
                        Trans::Transpose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (ib))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                        );
                        let w4_o = w4_.clone();
                        strmm(
                            Side::Right,
                            Uplo::Lower,
                            Trans::Transpose,
                            Diag::NonUnit,
                            ((n - (i + ib)) + 1),
                            ib,
                            one,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32
                                    - ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                        );
                        let w6_o = w6_.clone();
                        sgemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            ((n - (i + ib)) + 1),
                            ib,
                            (i - 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            one,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    slall2(Uplo::Lower, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    ssyrk(
                        Uplo::Lower,
                        Trans::NoTranspose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    }

    Ok(())
}

/// Real Double Precision implementation of `dlallm_blocked`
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
pub fn dlallm_blocked(uplo: Uplo, n: i32, mut a: &mut Fa<f64>, lda: i32) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut ib: i32 = 0;
    let mut nb: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    nb = ilaenv(
        1,
        "DLALLM_BLOCKED",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if ((nb <= 1) || (nb >= n)) {
        {
            dlall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / nb);
    ki = ((nb * k) + 1);
    ib = ((n - ki) + 1);
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), ((n - (i + ib)) + 1))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w4_o = w4_.clone();
                        dtrmm(
                            Side::Left,
                            Uplo::Upper,
                            Trans::Transpose,
                            Diag::NonUnit,
                            ib,
                            ((n - (i + ib)) + 1),
                            one,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32
                                    - (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w6_o = w6_.clone();
                        dgemm(
                            Trans::Transpose,
                            Trans::NoTranspose,
                            ib,
                            ((n - (i + ib)) + 1),
                            (i - 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            one,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    dlall2(Uplo::Upper, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    dsyrk(
                        Uplo::Upper,
                        Trans::Transpose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (ib))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                        );
                        let w4_o = w4_.clone();
                        dtrmm(
                            Side::Right,
                            Uplo::Lower,
                            Trans::Transpose,
                            Diag::NonUnit,
                            ((n - (i + ib)) + 1),
                            ib,
                            one,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32
                                    - ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                        );
                        let w6_o = w6_.clone();
                        dgemm(
                            Trans::NoTranspose,
                            Trans::Transpose,
                            ((n - (i + ib)) + 1),
                            ib,
                            (i - 1),
                            one,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            one,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    dlall2(Uplo::Lower, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    dsyrk(
                        Uplo::Lower,
                        Trans::NoTranspose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    }

    Ok(())
}

/// Complex Single Precision implementation of `clallm_blocked`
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
pub fn clallm_blocked(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f32>>, lda: i32) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut ib: i32 = 0;
    let mut nb: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    nb = ilaenv(
        1,
        "CLALLM_BLOCKED",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if ((nb <= 1) || (nb >= n)) {
        {
            clall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / nb);
    ki = ((nb * k) + 1);
    ib = ((n - ki) + 1);
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), ((n - (i + ib)) + 1))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w4_o = w4_.clone();
                        ctrmm(
                            Side::Left,
                            Uplo::Upper,
                            Trans::ConjugateTranspose,
                            Diag::NonUnit,
                            ib,
                            ((n - (i + ib)) + 1),
                            cone,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32
                                    - (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w6_o = w6_.clone();
                        cgemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            ib,
                            ((n - (i + ib)) + 1),
                            (i - 1),
                            cone,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            cone,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    clall2(Uplo::Upper, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    cherk(
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (ib))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                        );
                        let w4_o = w4_.clone();
                        ctrmm(
                            Side::Right,
                            Uplo::Lower,
                            Trans::ConjugateTranspose,
                            Diag::NonUnit,
                            ((n - (i + ib)) + 1),
                            ib,
                            cone,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32
                                    - ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                        );
                        let w6_o = w6_.clone();
                        cgemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            ((n - (i + ib)) + 1),
                            ib,
                            (i - 1),
                            cone,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            cone,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    clall2(Uplo::Lower, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    cherk(
                        Uplo::Lower,
                        Trans::NoTranspose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlallm_blocked`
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
pub fn zlallm_blocked(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f64>>, lda: i32) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut ib: i32 = 0;
    let mut nb: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    nb = ilaenv(
        1,
        "ZLALLM_BLOCKED",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if ((nb <= 1) || (nb >= n)) {
        {
            zlall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / nb);
    ki = ((nb * k) + 1);
    ib = ((n - ki) + 1);
    if upper {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), ((n - (i + ib)) + 1))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w4_o = w4_.clone();
                        ztrmm(
                            Side::Left,
                            Uplo::Upper,
                            Trans::ConjugateTranspose,
                            Diag::NonUnit,
                            ib,
                            ((n - (i + ib)) + 1),
                            cone,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32
                                    - (1 - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                        );
                        let w6_o = w6_.clone();
                        zgemm(
                            Trans::ConjugateTranspose,
                            Trans::NoTranspose,
                            ib,
                            ((n - (i + ib)) + 1),
                            (i - 1),
                            cone,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            cone,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            (i - 1 + ((i + ib) - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, ((n - (i + ib)) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    zlall2(Uplo::Upper, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    zherk(
                        Uplo::Upper,
                        Trans::ConjugateTranspose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (ki, 1, -(nb));
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if ((i + ib) <= n) {
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (ib))),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w4_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                        );
                        let w4_o = w4_.clone();
                        ztrmm(
                            Side::Right,
                            Uplo::Lower,
                            Trans::ConjugateTranspose,
                            Diag::NonUnit,
                            ((n - (i + ib)) + 1),
                            ib,
                            cone,
                            &w2_,
                            lda,
                            &mut w4_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(w4_c, i32::max(1, (ib))),
                            &w4_,
                            &w4_o,
                        );
                    }
                    {
                        let w2_ld = (lda).max(1);
                        let w2_ = mwin(
                            a,
                            ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((a.len() as i32
                                    - ((i + ib) - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, i32::max(((n - (i + ib)) + 1), (i - 1))),
                            ),
                        );
                        let w4_ld = (lda).max(1);
                        let w4_ = mwin(
                            a,
                            (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w4_ld,
                            i32::min(
                                ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w4_ld
                                    - 1)
                                    / w4_ld,
                                i32::max(1, i32::max((ib), (i - 1))),
                            ),
                        );
                        let (w6_ld, w6_c) = (
                            (lda).max(1),
                            (((a.len() as i32
                                - ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w6_ = mwin(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                        );
                        let w6_o = w6_.clone();
                        zgemm(
                            Trans::NoTranspose,
                            Trans::ConjugateTranspose,
                            ((n - (i + ib)) + 1),
                            ib,
                            (i - 1),
                            cone,
                            &w2_,
                            lda,
                            &w4_,
                            lda,
                            cone,
                            &mut w6_,
                            lda,
                        )?;
                        mput_(
                            a,
                            ((i + ib) - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            w6_ld,
                            i32::min(w6_c, i32::max(1, (ib))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (i - 1 + (i - 1) * (a.get_shape()[0] as i32))).max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w2_ = mwin(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                    );
                    let w2_o = w2_.clone();
                    zlall2(Uplo::Lower, ib, &mut w2_, lda)?;
                    info = 0;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ib))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (i - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, i32::max((ib), (i - 1))),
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
                        i32::min(w4_c, i32::max(1, (ib))),
                    );
                    let w4_o = w4_.clone();
                    zherk(
                        Uplo::Lower,
                        Trans::NoTranspose,
                        ib,
                        (i - 1),
                        one,
                        &w2_,
                        lda,
                        one,
                        &mut w4_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (i - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (ib))),
                        &w4_,
                        &w4_o,
                    );
                }
                ib = nb;
                i += st_;
            }
        }
    }

    Ok(())
}

/// Real Single Precision implementation of `slallm_recursive`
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
pub fn slallm_recursive(uplo: Uplo, n: i32, mut a: &mut Fa<f32>, lda: i32) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut nx: i32 = 0;
    let mut k: i32 = 0;
    let mut aii: f32 = zero;
    let mut ajj: f32 = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if (n == 1) {
        a[(1_i32, 1_i32)] = (a[(1_i32, 1_i32)] * a[(1_i32, 1_i32)]);
        {
            return Ok(());
        }
    }
    nx = ilaenv(
        3,
        "SLALLM_RECURSIVE",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if (n <= nx) {
        {
            slall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / 2);
    if upper {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            slallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            ssyrk(
                Uplo::Upper,
                Trans::Transpose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            strmm(
                Side::Left,
                Uplo::Upper,
                Trans::Transpose,
                Diag::NonUnit,
                k,
                (n - k),
                one,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            slallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            slallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            ssyrk(
                Uplo::Lower,
                Trans::NoTranspose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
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
                i32::min(w2_c, i32::max(1, (k))),
            );
            let w2_o = w2_.clone();
            strmm(
                Side::Right,
                Uplo::Lower,
                Trans::Transpose,
                Diag::NonUnit,
                (n - k),
                k,
                one,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (k))),
                &w2_,
                &w2_o,
            );
        }
        {
            slallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    }

    Ok(())
}

/// Real Double Precision implementation of `dlallm_recursive`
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
pub fn dlallm_recursive(uplo: Uplo, n: i32, mut a: &mut Fa<f64>, lda: i32) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut nx: i32 = 0;
    let mut k: i32 = 0;
    let mut aii: f64 = zero;
    let mut ajj: f64 = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if (n == 1) {
        a[(1_i32, 1_i32)] = (a[(1_i32, 1_i32)] * a[(1_i32, 1_i32)]);
        {
            return Ok(());
        }
    }
    nx = ilaenv(
        3,
        "DLALLM_RECURSIVE",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if (n <= nx) {
        {
            dlall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / 2);
    if upper {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            dlallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            dsyrk(
                Uplo::Upper,
                Trans::Transpose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            dtrmm(
                Side::Left,
                Uplo::Upper,
                Trans::Transpose,
                Diag::NonUnit,
                k,
                (n - k),
                one,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            dlallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            dlallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            dsyrk(
                Uplo::Lower,
                Trans::NoTranspose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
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
                i32::min(w2_c, i32::max(1, (k))),
            );
            let w2_o = w2_.clone();
            dtrmm(
                Side::Right,
                Uplo::Lower,
                Trans::Transpose,
                Diag::NonUnit,
                (n - k),
                k,
                one,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (k))),
                &w2_,
                &w2_o,
            );
        }
        {
            dlallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    }

    Ok(())
}

/// Complex Single Precision implementation of `clallm_recursive`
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
pub fn clallm_recursive(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f32>>, lda: i32) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut nx: i32 = 0;
    let mut k: i32 = 0;
    let mut aii: Complex<f32> = czero;
    let mut ajj: Complex<f32> = czero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if (n == 1) {
        a[(1_i32, 1_i32)] =
            T::from_real((a[(1_i32, 1_i32)] * (a[(1_i32, 1_i32)]).conjugate()).real_part());
        {
            return Ok(());
        }
    }
    nx = ilaenv(
        3,
        "CLALLM_RECURSIVE",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if (n <= nx) {
        {
            clall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / 2);
    if upper {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            clallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            cherk(
                Uplo::Upper,
                Trans::ConjugateTranspose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            ctrmm(
                Side::Left,
                Uplo::Upper,
                Trans::ConjugateTranspose,
                Diag::NonUnit,
                k,
                (n - k),
                cone,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            clallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            clallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            cherk(
                Uplo::Lower,
                Trans::NoTranspose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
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
                i32::min(w2_c, i32::max(1, (k))),
            );
            let w2_o = w2_.clone();
            ctrmm(
                Side::Right,
                Uplo::Lower,
                Trans::ConjugateTranspose,
                Diag::NonUnit,
                (n - k),
                k,
                cone,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (k))),
                &w2_,
                &w2_o,
            );
        }
        {
            clallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlallm_recursive`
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
pub fn zlallm_recursive(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f64>>, lda: i32) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut nx: i32 = 0;
    let mut k: i32 = 0;
    let mut aii: Complex<f64> = czero;
    let mut ajj: Complex<f64> = czero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if (n == 1) {
        a[(1_i32, 1_i32)] =
            T::from_real((a[(1_i32, 1_i32)] * (a[(1_i32, 1_i32)]).conjugate()).real_part());
        {
            return Ok(());
        }
    }
    nx = ilaenv(
        3,
        "ZLALLM_RECURSIVE",
        &uplo.to_char().to_string(),
        n,
        -(1),
        -(1),
        -(1),
    );
    if (n <= nx) {
        {
            zlall2(uplo, n, a, lda)?;
            info = 0;
        }
        {
            return Ok(());
        }
    }
    k = (n / 2);
    if upper {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            zlallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            zherk(
                Uplo::Upper,
                Trans::ConjugateTranspose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32))).max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            ztrmm(
                Side::Left,
                Uplo::Upper,
                Trans::ConjugateTranspose,
                Diag::NonUnit,
                k,
                (n - k),
                cone,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                (1 - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            zlallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w2_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
            );
            let w2_o = w2_.clone();
            zlallm_recursive(uplo, (n - k), &mut w2_, lda)?;
            info = 0;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n - k))),
                &w2_,
                &w2_o,
            );
        }
        {
            let w2_ld = (lda).max(1);
            let w2_ = mwin(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(
                    ((a.len() as i32 - ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
                        + w2_ld
                        - 1)
                        / w2_ld,
                    i32::max(1, i32::max((n - k), (k))),
                ),
            );
            let (w4_ld, w4_c) = (
                (lda).max(1),
                (((a.len() as i32 - ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)))
                    .max(1)
                    + (lda).max(1)
                    - 1)
                    / (lda).max(1))
                .max(1),
            );
            let mut w4_ = mwin(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
            );
            let w4_o = w4_.clone();
            zherk(
                Uplo::Lower,
                Trans::NoTranspose,
                (n - k),
                k,
                one,
                &w2_,
                lda,
                one,
                &mut w4_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + ((k + 1) - 1) * (a.get_shape()[0] as i32)),
                w4_ld,
                i32::min(w4_c, i32::max(1, (n - k))),
                &w4_,
                &w4_o,
            );
        }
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
                i32::min(w2_c, i32::max(1, (k))),
            );
            let w2_o = w2_.clone();
            ztrmm(
                Side::Right,
                Uplo::Lower,
                Trans::ConjugateTranspose,
                Diag::NonUnit,
                (n - k),
                k,
                cone,
                a,
                lda,
                &mut w2_,
                lda,
            )?;
            mput_(
                a,
                ((k + 1) - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                w2_ld,
                i32::min(w2_c, i32::max(1, (k))),
                &w2_,
                &w2_o,
            );
        }
        {
            zlallm_recursive(uplo, k, a, lda)?;
            info = 0;
        }
    }

    Ok(())
}

/// Real Single Precision implementation of `slallm`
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
pub fn slallm(uplo: Uplo, n: i32, mut a: &mut Fa<f32>, lda: i32) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    {
        slallm_recursive(uplo, n, a, lda)?;
        info = 0;
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dlallm`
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
pub fn dlallm(uplo: Uplo, n: i32, mut a: &mut Fa<f64>, lda: i32) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    {
        dlallm_recursive(uplo, n, a, lda)?;
        info = 0;
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `clallm`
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
pub fn clallm(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f32>>, lda: i32) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    {
        clallm_recursive(uplo, n, a, lda)?;
        info = 0;
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlallm`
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
pub fn zlallm(uplo: Uplo, n: i32, mut a: &mut Fa<Complex<f64>>, lda: i32) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut upper: bool = false;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (n == 0) {
        {
            return Ok(());
        }
    }
    {
        zlallm_recursive(uplo, n, a, lda)?;
        info = 0;
    }
    {
        return Ok(());
    }

    Ok(())
}
