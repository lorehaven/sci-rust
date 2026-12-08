//! Computes the entries of `D(1..n)` as specified by `mode`, `cond` and `irsign`, for the test-matrix generators.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATM1 computes the entries of D(1..N) as specified by
//! MODE, COND and IRSIGN. IDIST and ISEED determine the generation
//! of random numbers. SLATM1 is called by SLATMR to generate
//! random test matrices for LAPACK programs.
//!
//! # Arguments
//! - `mode`: `[in]`
//!   Type: INTEGER
//!   On entry describes how D is to be computed:
//!   MODE = 0 means do not change D.
//!   MODE = 1 sets D(1)=1 and D(2:N)=1.0/COND
//!   MODE = 2 sets D(1:N-1)=1 and D(N)=1.0/COND
//!   MODE = 3 sets D(I)=COND**(-(I-1)/(N-1))
//!   MODE = 4 sets D(i)=1 - (i-1)/(N-1)*(1 - 1/COND)
//!   MODE = 5 sets D to random numbers in the range
//!   ( 1/COND , 1 ) such that their logarithms
//!   are uniformly distributed.
//!   MODE = 6 set D to random numbers from same distribution
//!   as the rest of the matrix.
//!   MODE < 0 has the same meaning as ABS(MODE), except that
//!   the order of the elements of D is reversed.
//!   Thus if MODE is positive, D has entries ranging from
//!   1 to 1/COND, if negative, from 1/COND to 1,
//!   Not modified.
//! - `cond`: `[in]`
//!   Type: REAL
//!   On entry, used as described under MODE above.
//!   If used, it must be >= 1. Not modified.
//! - `irsign`: `[in]`
//!   Type: INTEGER
//!   On entry, if MODE neither -6, 0 nor 6, determines sign of
//!   entries of D
//!   0 => leave entries of D unchanged
//!   1 => multiply each entry of D by 1 or -1 with probability .5
//! - `idist`: `[in]`
//!   Type: INTEGER
//!   On entry, IDIST specifies the type of distribution to be
//!   used to generate a random matrix .
//!   1 => UNIFORM( 0, 1 )
//!   2 => UNIFORM( -1, 1 )
//!   3 => NORMAL( 0, 1 )
//!   Not modified.
//! - `iseed`: `[in,out]`
//!   Type: INTEGER array, dimension ( 4 )
//!   On entry ISEED specifies the seed of the random number
//!   generator. The random number generator uses a
//!   linear congruential sequence limited to small
//!   integers, and so should produce machine independent
//!   random numbers. The values of ISEED are changed on
//!   exit, and can be used in the next call to SLATM1
//!   to continue the same random number sequence.
//!   Changed on exit.
//! - `d`: `[in,out]`
//!   Type: REAL array, dimension ( N )
//!   Array to be computed according to MODE, COND and IRSIGN.
//!   May be changed on exit if MODE is nonzero.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Number of entries of D. Not modified.
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(clippy::suboptimal_flops, unreachable_code)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::error::{LapackError, Result};
use crate::laran::{dlaran, slaran};
use crate::larnd::{clarnd, zlarnd};
use crate::larnv::{clarnv, dlarnv, slarnv, zlarnv};

use crate::helpers::seed::larnv_seed;

type Fa<T> = FortranArray<T>;

/// Real Single Precision implementation of `slatm1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn slatm1(
    mode: i32,
    cond: f32,
    irsign: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<f32>,
    n: i32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut alpha: f32 = zero;
    let mut temp: f32 = zero;
    info = 0;
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if !(-(6)..=6).contains(&mode) {
        info = -(1);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && ((irsign != 0) && (irsign != 1)))
    {
        info = -(2);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(3);
    } else if (((mode == 6) || (mode == -(6))) && !(1..=3).contains(&idist)) {
        info = -(4);
    } else if (n < 0) {
        info = -(7);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (mode != 0) {
        'l120: {
            'l110: {
                'l90: {
                    'l70: {
                        'l50: {
                            'l30: {
                                'l10: {
                                    if ((i32::abs(mode)) == 1) {
                                        break 'l10;
                                    }
                                    if ((i32::abs(mode)) == 2) {
                                        break 'l30;
                                    }
                                    if ((i32::abs(mode)) == 3) {
                                        break 'l50;
                                    }
                                    if ((i32::abs(mode)) == 4) {
                                        break 'l70;
                                    }
                                    if ((i32::abs(mode)) == 5) {
                                        break 'l90;
                                    }
                                    if ((i32::abs(mode)) == 6) {
                                        break 'l110;
                                    }
                                }

                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = (one / cond);

                                        i += st_;
                                    }
                                }
                                d[1_i32] = one;
                                break 'l120;
                            }

                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = one;

                                    i += st_;
                                }
                            }
                            d[n] = (one / cond);
                            break 'l120;
                        }

                        d[1_i32] = one;
                        if (n > 1) {
                            alpha = (cond).powf(-(one / fr(n - 1)));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = (alpha).powi(i - 1);

                                    i += st_;
                                }
                            }
                        }
                        break 'l120;
                    }

                    d[1_i32] = one;
                    if (n > 1) {
                        temp = (one / cond);
                        alpha = ((one - temp) / fr(n - 1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                d[i] = ((fr(n - i) * alpha) + temp);

                                i += st_;
                            }
                        }
                    }
                    break 'l120;
                }

                alpha = (one / cond).ln();
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        d[i] = (alpha * { slaran(iseed) }).exp();

                        i += st_;
                    }
                }
                break 'l120;
            }

            {
                larnv_seed(slarnv, idist, iseed, n, d);
            }
        }

        if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == 1)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    temp = slaran(iseed);
                    if (temp > lit(0.5)) {
                        d[i] = -(d[i]);
                    }

                    i += st_;
                }
            }
        }
        if (mode < 0) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    temp = d[i];
                    d[i] = d[((n + 1) - i)];
                    d[((n + 1) - i)] = temp;

                    i += st_;
                }
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dlatm1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dlatm1(
    mode: i32,
    cond: f64,
    irsign: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<f64>,
    n: i32,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut alpha: f64 = zero;
    let mut temp: f64 = zero;
    info = 0;
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if !(-(6)..=6).contains(&mode) {
        info = -(1);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && ((irsign != 0) && (irsign != 1)))
    {
        info = -(2);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(3);
    } else if (((mode == 6) || (mode == -(6))) && !(1..=3).contains(&idist)) {
        info = -(4);
    } else if (n < 0) {
        info = -(7);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (mode != 0) {
        'l120: {
            'l110: {
                'l90: {
                    'l70: {
                        'l50: {
                            'l30: {
                                'l10: {
                                    if ((i32::abs(mode)) == 1) {
                                        break 'l10;
                                    }
                                    if ((i32::abs(mode)) == 2) {
                                        break 'l30;
                                    }
                                    if ((i32::abs(mode)) == 3) {
                                        break 'l50;
                                    }
                                    if ((i32::abs(mode)) == 4) {
                                        break 'l70;
                                    }
                                    if ((i32::abs(mode)) == 5) {
                                        break 'l90;
                                    }
                                    if ((i32::abs(mode)) == 6) {
                                        break 'l110;
                                    }
                                }

                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = (one / cond);

                                        i += st_;
                                    }
                                }
                                d[1_i32] = one;
                                break 'l120;
                            }

                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = one;

                                    i += st_;
                                }
                            }
                            d[n] = (one / cond);
                            break 'l120;
                        }

                        d[1_i32] = one;
                        if (n > 1) {
                            alpha = (cond).powf(-(one / fr(n - 1)));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = (alpha).powi(i - 1);

                                    i += st_;
                                }
                            }
                        }
                        break 'l120;
                    }

                    d[1_i32] = one;
                    if (n > 1) {
                        temp = (one / cond);
                        alpha = ((one - temp) / fr(n - 1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                d[i] = ((fr(n - i) * alpha) + temp);

                                i += st_;
                            }
                        }
                    }
                    break 'l120;
                }

                alpha = (one / cond).ln();
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        d[i] = (alpha * { dlaran(iseed) }).exp();

                        i += st_;
                    }
                }
                break 'l120;
            }

            {
                larnv_seed(dlarnv, idist, iseed, n, d);
            }
        }

        if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == 1)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    temp = dlaran(iseed);
                    if (temp > lit(0.5)) {
                        d[i] = -(d[i]);
                    }

                    i += st_;
                }
            }
        }
        if (mode < 0) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    temp = d[i];
                    d[i] = d[((n + 1) - i)];
                    d[((n + 1) - i)] = temp;

                    i += st_;
                }
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `clatm1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn clatm1(
    mode: i32,
    cond: f32,
    irsign: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<Complex<f32>>,
    n: i32,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut alpha: f32 = zero;
    let mut temp: f32 = zero;
    let mut ctemp: Complex<f32> = czero;
    info = 0;
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if !(-(6)..=6).contains(&mode) {
        info = -(1);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && ((irsign != 0) && (irsign != 1)))
    {
        info = -(2);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(3);
    } else if (((mode == 6) || (mode == -(6))) && !(1..=4).contains(&idist)) {
        info = -(4);
    } else if (n < 0) {
        info = -(7);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (mode != 0) {
        'l120: {
            'l110: {
                'l90: {
                    'l70: {
                        'l50: {
                            'l30: {
                                'l10: {
                                    if ((i32::abs(mode)) == 1) {
                                        break 'l10;
                                    }
                                    if ((i32::abs(mode)) == 2) {
                                        break 'l30;
                                    }
                                    if ((i32::abs(mode)) == 3) {
                                        break 'l50;
                                    }
                                    if ((i32::abs(mode)) == 4) {
                                        break 'l70;
                                    }
                                    if ((i32::abs(mode)) == 5) {
                                        break 'l90;
                                    }
                                    if ((i32::abs(mode)) == 6) {
                                        break 'l110;
                                    }
                                }

                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = T::from_real(one / cond);

                                        i += st_;
                                    }
                                }
                                d[1_i32] = T::from_real(one);
                                break 'l120;
                            }

                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = T::from_real(one);

                                    i += st_;
                                }
                            }
                            d[n] = T::from_real(one / cond);
                            break 'l120;
                        }

                        d[1_i32] = T::from_real(one);
                        if (n > 1) {
                            alpha = (cond).powf(-(one / fr(n - 1)));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = T::from_real((alpha).powi(i - 1));

                                    i += st_;
                                }
                            }
                        }
                        break 'l120;
                    }

                    d[1_i32] = T::from_real(one);
                    if (n > 1) {
                        temp = (one / cond);
                        alpha = ((one - temp) / fr(n - 1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                d[i] = T::from_real((fr(n - i) * alpha) + temp);

                                i += st_;
                            }
                        }
                    }
                    break 'l120;
                }

                alpha = (one / cond).ln();
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        d[i] = T::from_real((alpha * { slaran(iseed) }).exp());

                        i += st_;
                    }
                }
                break 'l120;
            }

            {
                larnv_seed(clarnv, idist, iseed, n, d);
            }
        }

        if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == 1)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ctemp = clarnd(3, iseed);
                    d[i] *= (ctemp.fortran_div(T::from_real(ctemp.modulus())));

                    i += st_;
                }
            }
        }
        if (mode < 0) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ctemp = d[i];
                    d[i] = d[((n + 1) - i)];
                    d[((n + 1) - i)] = ctemp;

                    i += st_;
                }
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlatm1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zlatm1(
    mode: i32,
    cond: f64,
    irsign: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<Complex<f64>>,
    n: i32,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut i: i32 = 0;
    let mut alpha: f64 = zero;
    let mut temp: f64 = zero;
    let mut ctemp: Complex<f64> = czero;
    info = 0;
    if (n == 0) {
        {
            return Ok(());
        }
    }
    if !(-(6)..=6).contains(&mode) {
        info = -(1);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && ((irsign != 0) && (irsign != 1)))
    {
        info = -(2);
    } else if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (cond < one)) {
        info = -(3);
    } else if (((mode == 6) || (mode == -(6))) && !(1..=4).contains(&idist)) {
        info = -(4);
    } else if (n < 0) {
        info = -(7);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (mode != 0) {
        'l120: {
            'l110: {
                'l90: {
                    'l70: {
                        'l50: {
                            'l30: {
                                'l10: {
                                    if ((i32::abs(mode)) == 1) {
                                        break 'l10;
                                    }
                                    if ((i32::abs(mode)) == 2) {
                                        break 'l30;
                                    }
                                    if ((i32::abs(mode)) == 3) {
                                        break 'l50;
                                    }
                                    if ((i32::abs(mode)) == 4) {
                                        break 'l70;
                                    }
                                    if ((i32::abs(mode)) == 5) {
                                        break 'l90;
                                    }
                                    if ((i32::abs(mode)) == 6) {
                                        break 'l110;
                                    }
                                }

                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = T::from_real(one / cond);

                                        i += st_;
                                    }
                                }
                                d[1_i32] = T::from_real(one);
                                break 'l120;
                            }

                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = T::from_real(one);

                                    i += st_;
                                }
                            }
                            d[n] = T::from_real(one / cond);
                            break 'l120;
                        }

                        d[1_i32] = T::from_real(one);
                        if (n > 1) {
                            alpha = (cond).powf(-(one / fr(n - 1)));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = T::from_real((alpha).powi(i - 1));

                                    i += st_;
                                }
                            }
                        }
                        break 'l120;
                    }

                    d[1_i32] = T::from_real(one);
                    if (n > 1) {
                        temp = (one / cond);
                        alpha = ((one - temp) / fr(n - 1));
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                d[i] = T::from_real((fr(n - i) * alpha) + temp);

                                i += st_;
                            }
                        }
                    }
                    break 'l120;
                }

                alpha = (one / cond).ln();
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        d[i] = T::from_real((alpha * { dlaran(iseed) }).exp());

                        i += st_;
                    }
                }
                break 'l120;
            }

            {
                larnv_seed(zlarnv, idist, iseed, n, d);
            }
        }

        if ((((mode != -(6)) && (mode != 0)) && (mode != 6)) && (irsign == 1)) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ctemp = zlarnd(3, iseed);
                    d[i] *= (ctemp.fortran_div(T::from_real(ctemp.modulus())));

                    i += st_;
                }
            }
        }
        if (mode < 0) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (n / 2), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ctemp = d[i];
                    d[i] = d[((n + 1) - i)];
                    d[((n + 1) - i)] = ctemp;

                    i += st_;
                }
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
