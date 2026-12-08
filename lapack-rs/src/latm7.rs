//! Computes the entries of `D(1..rank)` as specified by `mode`, `cond` and `irsign` (`latmt`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLATM7 computes the entries of D as specified by MODE
//! COND and IRSIGN. IDIST and ISEED determine the generation
//! of random numbers. SLATM7 is called by SLATMT to generate
//! random test matrices.
//! MODE   - INTEGER
//! On entry describes how D is to be computed:
//! MODE = 0 means do not change D.
//!
//! MODE = 1 sets D(1)=1 and D(2:RANK)=1.0/COND
//! MODE = 2 sets D(1:RANK-1)=1 and D(RANK)=1.0/COND
//! MODE = 3 sets D(I)=COND**(-(I-1)/(RANK-1)) I=1:RANK
//!
//! MODE = 4 sets D(i)=1 - (i-1)/(N-1)*(1 - 1/COND)
//! MODE = 5 sets D to random numbers in the range
//! ( 1/COND , 1 ) such that their logarithms
//! are uniformly distributed.
//! MODE = 6 set D to random numbers from same distribution
//! as the rest of the matrix.
//! MODE < 0 has the same meaning as ABS(MODE), except that
//! the order of the elements of D is reversed.
//! Thus if MODE is positive, D has entries ranging from
//! 1 to 1/COND, if negative, from 1/COND to 1,
//! Not modified.
//!
//! COND   - REAL
//! On entry, used as described under MODE above.
//! If used, it must be >= 1. Not modified.
//!
//! IRSIGN - INTEGER
//! On entry, if MODE neither -6, 0 nor 6, determines sign of
//! entries of D
//! 0 => leave entries of D unchanged
//! 1 => multiply each entry of D by 1 or -1 with probability .5
//!
//! IDIST  - CHARACTER*1
//! On entry, IDIST specifies the type of distribution to be
//! used to generate a random matrix .
//! 1 => UNIFORM( 0, 1 )
//! 2 => UNIFORM( -1, 1 )
//! 3 => NORMAL( 0, 1 )
//! Not modified.
//!
//! ISEED  - INTEGER array, dimension ( 4 )
//! On entry ISEED specifies the seed of the random number
//! generator. The random number generator uses a
//! linear congruential sequence limited to small
//! integers, and so should produce machine independent
//! random numbers. The values of ISEED are changed on
//! exit, and can be used in the next call to SLATM7
//! to continue the same random number sequence.
//! Changed on exit.
//!
//! D      - REAL array, dimension ( MIN( M , N ) )
//! Array to be computed according to MODE, COND and IRSIGN.
//! May be changed on exit if MODE is nonzero.
//!
//! N      - INTEGER
//! Number of entries of D. Not modified.
//!
//! RANK   - INTEGER
//! The rank of matrix to be generated for modes 1,2,3 only.
//! D( RANK+1:N ) = 0.
//! Not modified.
//!
//! INFO   - INTEGER
//! 0  => normal termination
//! -1  => if MODE not in range -6 to 6
//! -2  => if MODE neither -6, 0 nor 6, and
//! IRSIGN neither 0 nor 1
//! -3  => if MODE neither -6, 0 nor 6 and COND less than 1
//! -4  => if MODE equals 6 or -6 and IDIST not in range 1 to 3
//! -7  => if N negative
//!
//! # Arguments
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(clippy::suboptimal_flops, unreachable_code)]

use fortran_array::prelude::*;
use num_core::{One, Zero};

use crate::error::{LapackError, Result};
use crate::laran::{dlaran, slaran};
use crate::larnv::{dlarnv, slarnv};

use crate::helpers::seed::larnv_seed;

type Fa<T> = FortranArray<T>;

/// Real Single Precision implementation of `slatm7`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn slatm7(
    mode: i32,
    cond: f32,
    irsign: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<f32>,
    n: i32,
    rank: i32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut alpha: f32 = zero;
    let mut temp: f32 = zero;
    let mut i: i32 = 0;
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
        'l240: {
            'l230: {
                'l210: {
                    'l190: {
                        'l160: {
                            'l130: {
                                'l100: {
                                    if ((i32::abs(mode)) == 1) {
                                        break 'l100;
                                    }
                                    if ((i32::abs(mode)) == 2) {
                                        break 'l130;
                                    }
                                    if ((i32::abs(mode)) == 3) {
                                        break 'l160;
                                    }
                                    if ((i32::abs(mode)) == 4) {
                                        break 'l190;
                                    }
                                    if ((i32::abs(mode)) == 5) {
                                        break 'l210;
                                    }
                                    if ((i32::abs(mode)) == 6) {
                                        break 'l230;
                                    }
                                }

                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = (one / cond);

                                        i += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = zero;

                                        i += st_;
                                    }
                                }
                                d[1_i32] = one;
                                break 'l240;
                            }

                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (rank - 1), 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = one;

                                    i += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = zero;

                                    i += st_;
                                }
                            }
                            d[rank] = (one / cond);
                            break 'l240;
                        }

                        d[1_i32] = one;
                        if ((n > 1) && (rank > 1)) {
                            alpha = (cond).powf(-(one / fr(rank - 1)));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = (alpha).powi(i - 1);

                                    i += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = zero;

                                    i += st_;
                                }
                            }
                        }
                        break 'l240;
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
                    break 'l240;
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
                break 'l240;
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

/// Real Double Precision implementation of `dlatm7`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dlatm7(
    mode: i32,
    cond: f64,
    irsign: i32,
    idist: i32,
    mut iseed: &mut Fa<i32>,
    mut d: &mut Fa<f64>,
    n: i32,
    rank: i32,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut alpha: f64 = zero;
    let mut temp: f64 = zero;
    let mut i: i32 = 0;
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
        'l240: {
            'l230: {
                'l210: {
                    'l190: {
                        'l160: {
                            'l130: {
                                'l100: {
                                    if ((i32::abs(mode)) == 1) {
                                        break 'l100;
                                    }
                                    if ((i32::abs(mode)) == 2) {
                                        break 'l130;
                                    }
                                    if ((i32::abs(mode)) == 3) {
                                        break 'l160;
                                    }
                                    if ((i32::abs(mode)) == 4) {
                                        break 'l190;
                                    }
                                    if ((i32::abs(mode)) == 5) {
                                        break 'l210;
                                    }
                                    if ((i32::abs(mode)) == 6) {
                                        break 'l230;
                                    }
                                }

                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = (one / cond);

                                        i += st_;
                                    }
                                }
                                {
                                    let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                                    i = lo_;
                                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                        d[i] = zero;

                                        i += st_;
                                    }
                                }
                                d[1_i32] = one;
                                break 'l240;
                            }

                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (rank - 1), 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = one;

                                    i += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = zero;

                                    i += st_;
                                }
                            }
                            d[rank] = (one / cond);
                            break 'l240;
                        }

                        d[1_i32] = one;
                        if ((n > 1) && (rank > 1)) {
                            alpha = (cond).powf(-(one / fr(rank - 1)));
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (2, rank, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = (alpha).powi(i - 1);

                                    i += st_;
                                }
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    d[i] = zero;

                                    i += st_;
                                }
                            }
                        }
                        break 'l240;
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
                    break 'l240;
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
                break 'l240;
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
