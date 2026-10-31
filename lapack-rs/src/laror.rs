//! Pre- and/or post-multiplies an `m` by `n` matrix by a random orthogonal (unitary) matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLAROR pre- or post-multiplies an M by N matrix A by a random
//! orthogonal matrix U, overwriting A.  A may optionally be initialized
//! to the identity matrix before multiplying by U.  U is generated using
//! the method of G.W. Stewart (SIAM J. Numer. Anal. 17, 1980, 403-409).
//!
//! # Arguments
//! - `side`: `[in]`
//!   Type: CHARACTER*1
//!   Specifies whether A is multiplied on the left or right by U.
//!   = 'L':         Multiply A on the left (premultiply) by U
//!   = 'R':         Multiply A on the right (postmultiply) by U'
//!   = 'C' or 'T':  Multiply A on the left by U and the right
//!   by U' (Here, U' means U-transpose.)
//! - `init`: `[in]`
//!   Type: CHARACTER*1
//!   Specifies whether or not A should be initialized to the
//!   identity matrix.
//!   = 'I':  Initialize A to (a section of) the identity matrix
//!   before applying U.
//!   = 'N':  No initialization.  Apply U to the input matrix A.
//!   INIT = 'I' may be used to generate square or rectangular
//!   orthogonal matrices:
//!   For M = N and SIDE = 'L' or 'R', the rows will be orthogonal
//!   to each other, as will the columns.
//!   If M < N, SIDE = 'R' produces a dense matrix whose rows are
//!   orthogonal and whose columns are not, while SIDE = 'L'
//!   produces a matrix whose rows are orthogonal, and whose first
//!   M columns are orthogonal, and whose remaining columns are
//!   zero.
//!   If M > N, SIDE = 'L' produces a dense matrix whose columns
//!   are orthogonal and whose rows are not, while SIDE = 'R'
//!   produces a matrix whose columns are orthogonal, and whose
//!   first M rows are orthogonal, and whose remaining rows are
//!   zero.
//! - `m`: `[in]`
//!   Type: INTEGER
//!   The number of rows of A.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   The number of columns of A.
//! - `a`: `[in,out]`
//!   Type: REAL array, dimension (LDA, N)
//!   On entry, the array A.
//!   On exit, overwritten by U A ( if SIDE = 'L' ),
//!   or by A U ( if SIDE = 'R' ),
//!   or by U A U' ( if SIDE = 'C' or 'T').
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of the array A.  LDA >= max(1,M).
//! - `iseed`: `[in,out]`
//!   Type: INTEGER array, dimension (4)
//!   On entry ISEED specifies the seed of the random number
//!   generator. The array elements should be between 0 and 4095;
//!   if not they will be reduced mod 4096.  Also, ISEED(4) must
//!   be odd.  The random number generator uses a linear
//!   congruential sequence limited to small integers, and so
//!   should produce machine independent random numbers. The
//!   values of ISEED are changed on exit, and can be used in the
//!   next call to SLAROR to continue the same random number
//!   sequence.
//! - `x`: `[out]`
//!   Type: REAL array, dimension (3*MAX( M, N ))
//!   Workspace of length
//!   2*M + N if SIDE = 'L',
//!   2*N + M if SIDE = 'R',
//!   3*N     if SIDE = 'C' or 'T'.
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

use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::ger::{cgerc, dger, sger, zgerc};
use crate::blas::lsame::lsame;
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacgv::{clacgv, zlacgv};
use crate::lamch::MachineParam;
use crate::larnd::{clarnd, dlarnd, slarnd, zlarnd};
use crate::laset::{claset, dlaset, slaset, zlaset};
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

/// Real Single Precision implementation of `slaror`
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
pub fn slaror(
    side: char,
    init: char,
    m: i32,
    n: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut iseed: &mut Fa<i32>,
    mut x: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut irow: i32 = 0;
    let mut itype: i32 = 0;
    let mut ixfrm: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut kbeg: i32 = 0;
    let mut nxfrm: i32 = 0;
    let mut factor: f32 = zero;
    let mut xnorm: f32 = zero;
    let mut xnorms: f32 = zero;
    info = 0;
    if ((n == 0) || (m == 0)) {
        {
            return Ok(());
        }
    }
    itype = 0;
    if lsame(side, 'L') {
        itype = 1;
    } else if lsame(side, 'R') {
        itype = 2;
    } else if (lsame(side, 'C') || lsame(side, 'T')) {
        itype = 3;
    }
    if (itype == 0) {
        info = -(1);
    } else if (m < 0) {
        info = -(3);
    } else if ((n < 0) || ((itype == 3) && (n != m))) {
        info = -(4);
    } else if (lda < m) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (itype == 1) {
        nxfrm = m;
    } else {
        nxfrm = n;
    }
    if lsame(init, 'I') {
        {
            slaset(None, m, n, zero, one, a, lda);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nxfrm, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            x[j] = zero;

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, nxfrm, 1);
        ixfrm = lo_;
        while (st_ > 0 && ixfrm <= hi_) || (st_ < 0 && ixfrm >= hi_) {
            kbeg = ((nxfrm - ixfrm) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kbeg, nxfrm, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    x[j] = {
                        let r_ = slarnd(3, iseed);
                        r_
                    };

                    j += st_;
                }
            }
            xnorm = {
                let w2_ = vwin(
                    x,
                    (kbeg - 1),
                    i32::min(
                        x.len() as i32 - (kbeg - 1),
                        i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = snrm2(ixfrm, &w2_, 1);
                r_
            };
            xnorms = fsign(xnorm, x[kbeg]);
            x[(kbeg + nxfrm)] = fsign(one, -(x[kbeg]));
            factor = (xnorms * (xnorms + x[kbeg]));
            if ((factor).abs() < lit(1e-20)) {
                info = 1;
                return Err(LapackError::invalid_argument(info, "invalid argument"));
                {
                    return Ok(());
                }
            } else {
                factor = (one / factor);
            }
            x[kbeg] = (x[kbeg] + xnorms);
            if ((itype == 1) || (itype == 3)) {
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((ixfrm), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    sgemv(
                        Trans::Transpose,
                        ixfrm,
                        n,
                        one,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        zero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                    );
                    let w6_o = w6_.clone();
                    sger(ixfrm, n, -(factor), &w2_, 1, &w4_, 1, &mut w6_, lda)?;
                    mput_(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if ((itype == 2) || (itype == 3)) {
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (ixfrm)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (ixfrm)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    sgemv(
                        Trans::NoTranspose,
                        m,
                        ixfrm,
                        one,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        zero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                    );
                    let w6_o = w6_.clone();
                    sger(m, ixfrm, -(factor), &w2_, 1, &w4_, 1, &mut w6_, lda)?;
                    mput_(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                        &w6_,
                        &w6_o,
                    );
                }
            }

            ixfrm += st_;
        }
    }
    x[(2 * nxfrm)] = fsign(one, {
        let r_ = slarnd(3, iseed);
        r_
    });
    if ((itype == 1) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            irow = lo_;
            while (st_ > 0 && irow <= hi_) || (st_ < 0 && irow >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    sscal(n, x[(nxfrm + irow)], &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }

                irow += st_;
            }
        }
    }
    if ((itype == 2) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    sscal(m, x[(nxfrm + jcol)], &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcol += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dlaror`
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
pub fn dlaror(
    side: char,
    init: char,
    m: i32,
    n: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut iseed: &mut Fa<i32>,
    mut x: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut irow: i32 = 0;
    let mut itype: i32 = 0;
    let mut ixfrm: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut kbeg: i32 = 0;
    let mut nxfrm: i32 = 0;
    let mut factor: f64 = zero;
    let mut xnorm: f64 = zero;
    let mut xnorms: f64 = zero;
    info = 0;
    if ((n == 0) || (m == 0)) {
        {
            return Ok(());
        }
    }
    itype = 0;
    if lsame(side, 'L') {
        itype = 1;
    } else if lsame(side, 'R') {
        itype = 2;
    } else if (lsame(side, 'C') || lsame(side, 'T')) {
        itype = 3;
    }
    if (itype == 0) {
        info = -(1);
    } else if (m < 0) {
        info = -(3);
    } else if ((n < 0) || ((itype == 3) && (n != m))) {
        info = -(4);
    } else if (lda < m) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (itype == 1) {
        nxfrm = m;
    } else {
        nxfrm = n;
    }
    if lsame(init, 'I') {
        {
            dlaset(None, m, n, zero, one, a, lda);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nxfrm, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            x[j] = zero;

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, nxfrm, 1);
        ixfrm = lo_;
        while (st_ > 0 && ixfrm <= hi_) || (st_ < 0 && ixfrm >= hi_) {
            kbeg = ((nxfrm - ixfrm) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kbeg, nxfrm, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    x[j] = {
                        let r_ = dlarnd(3, iseed);
                        r_
                    };

                    j += st_;
                }
            }
            xnorm = {
                let w2_ = vwin(
                    x,
                    (kbeg - 1),
                    i32::min(
                        x.len() as i32 - (kbeg - 1),
                        i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = dnrm2(ixfrm, &w2_, 1);
                r_
            };
            xnorms = fsign(xnorm, x[kbeg]);
            x[(kbeg + nxfrm)] = fsign(one, -(x[kbeg]));
            factor = (xnorms * (xnorms + x[kbeg]));
            if ((factor).abs() < lit(1e-20)) {
                info = 1;
                return Err(LapackError::invalid_argument(info, "invalid argument"));
                {
                    return Ok(());
                }
            } else {
                factor = (one / factor);
            }
            x[kbeg] = (x[kbeg] + xnorms);
            if ((itype == 1) || (itype == 3)) {
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((ixfrm), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    dgemv(
                        Trans::Transpose,
                        ixfrm,
                        n,
                        one,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        zero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                    );
                    let w6_o = w6_.clone();
                    dger(ixfrm, n, -(factor), &w2_, 1, &w4_, 1, &mut w6_, lda)?;
                    mput_(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if ((itype == 2) || (itype == 3)) {
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (ixfrm)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (ixfrm)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    dgemv(
                        Trans::NoTranspose,
                        m,
                        ixfrm,
                        one,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        zero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                    );
                    let w6_o = w6_.clone();
                    dger(m, ixfrm, -(factor), &w2_, 1, &w4_, 1, &mut w6_, lda)?;
                    mput_(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                        &w6_,
                        &w6_o,
                    );
                }
            }

            ixfrm += st_;
        }
    }
    x[(2 * nxfrm)] = fsign(one, {
        let r_ = dlarnd(3, iseed);
        r_
    });
    if ((itype == 1) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            irow = lo_;
            while (st_ > 0 && irow <= hi_) || (st_ < 0 && irow >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    dscal(n, x[(nxfrm + irow)], &mut w2_, i32::signum(lda));
                    sput_(
                        a,
                        (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }

                irow += st_;
            }
        }
    }
    if ((itype == 2) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dscal(m, x[(nxfrm + jcol)], &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcol += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `claror`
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
pub fn claror(
    side: char,
    init: char,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut iseed: &mut Fa<i32>,
    mut x: &mut Fa<Complex<f32>>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut irow: i32 = 0;
    let mut itype: i32 = 0;
    let mut ixfrm: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut kbeg: i32 = 0;
    let mut nxfrm: i32 = 0;
    let mut factor: f32 = zero;
    let mut xabs: f32 = zero;
    let mut xnorm: f32 = zero;
    let mut csign: Complex<f32> = czero;
    let mut xnorms: Complex<f32> = czero;
    info = 0;
    if ((n == 0) || (m == 0)) {
        {
            return Ok(());
        }
    }
    itype = 0;
    if lsame(side, 'L') {
        itype = 1;
    } else if lsame(side, 'R') {
        itype = 2;
    } else if lsame(side, 'C') {
        itype = 3;
    } else if lsame(side, 'T') {
        itype = 4;
    }
    if (itype == 0) {
        info = -(1);
    } else if (m < 0) {
        info = -(3);
    } else if ((n < 0) || ((itype == 3) && (n != m))) {
        info = -(4);
    } else if (lda < m) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (itype == 1) {
        nxfrm = m;
    } else {
        nxfrm = n;
    }
    if lsame(init, 'I') {
        {
            claset(None, m, n, czero, cone, a, lda);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nxfrm, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            x[j] = czero;

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, nxfrm, 1);
        ixfrm = lo_;
        while (st_ > 0 && ixfrm <= hi_) || (st_ < 0 && ixfrm >= hi_) {
            kbeg = ((nxfrm - ixfrm) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kbeg, nxfrm, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    x[j] = {
                        let r_ = clarnd(3, iseed);
                        r_
                    };

                    j += st_;
                }
            }
            xnorm = {
                let w2_ = vwin(
                    x,
                    (kbeg - 1),
                    i32::min(
                        x.len() as i32 - (kbeg - 1),
                        i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = scnrm2(ixfrm, &w2_, 1);
                r_
            };
            xabs = x[kbeg].modulus();
            if (T::from_real(xabs) != czero) {
                csign = x[kbeg].fortran_div(T::from_real(xabs));
            } else {
                csign = cone;
            }
            xnorms = (csign * T::from_real(xnorm));
            x[(nxfrm + kbeg)] = neg(csign);
            factor = (xnorm * (xnorm + xabs));
            if ((factor).abs() < lit(1e-20)) {
                info = 1;
                return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                {
                    return Ok(());
                }
            } else {
                factor = (one / factor);
            }
            x[kbeg] = (x[kbeg] + xnorms);
            if (((itype == 1) || (itype == 3)) || (itype == 4)) {
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((ixfrm), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    cgemv(
                        Trans::ConjugateTranspose,
                        ixfrm,
                        n,
                        cone,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        czero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                    );
                    let w6_o = w6_.clone();
                    cgerc(
                        ixfrm,
                        n,
                        neg(T::new(factor, zero)),
                        &w2_,
                        1,
                        &w4_,
                        1,
                        &mut w6_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if ((itype >= 2) && (itype <= 4)) {
                if (itype == 4) {
                    {
                        let w2_n = (1 + (((ixfrm) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (kbeg - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        clacgv(ixfrm, &mut w2_, 1);
                        vput_(
                            x,
                            (kbeg - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (ixfrm)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (ixfrm)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    cgemv(
                        Trans::NoTranspose,
                        m,
                        ixfrm,
                        cone,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        czero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                    );
                    let w6_o = w6_.clone();
                    cgerc(
                        m,
                        ixfrm,
                        neg(T::new(factor, zero)),
                        &w2_,
                        1,
                        &w4_,
                        1,
                        &mut w6_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                        &w6_,
                        &w6_o,
                    );
                }
            }

            ixfrm += st_;
        }
    }
    x[1_i32] = {
        let r_ = clarnd(3, iseed);
        r_
    };
    xabs = x[1_i32].modulus();
    if (xabs != zero) {
        csign = x[1_i32].fortran_div(T::from_real(xabs));
    } else {
        csign = cone;
    }
    x[(2 * nxfrm)] = csign;
    if (((itype == 1) || (itype == 3)) || (itype == 4)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            irow = lo_;
            while (st_ > 0 && irow <= hi_) || (st_ < 0 && irow >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    cscal(
                        n,
                        (x[(nxfrm + irow)]).conjugate(),
                        &mut w2_,
                        i32::signum(lda),
                    );
                    sput_(
                        a,
                        (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }

                irow += st_;
            }
        }
    }
    if ((itype == 2) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    cscal(m, x[(nxfrm + jcol)], &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcol += st_;
            }
        }
    }
    if (itype == 4) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    cscal(m, (x[(nxfrm + jcol)]).conjugate(), &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcol += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zlaror`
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
pub fn zlaror(
    side: char,
    init: char,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut iseed: &mut Fa<i32>,
    mut x: &mut Fa<Complex<f64>>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut irow: i32 = 0;
    let mut itype: i32 = 0;
    let mut ixfrm: i32 = 0;
    let mut j: i32 = 0;
    let mut jcol: i32 = 0;
    let mut kbeg: i32 = 0;
    let mut nxfrm: i32 = 0;
    let mut factor: f64 = zero;
    let mut xabs: f64 = zero;
    let mut xnorm: f64 = zero;
    let mut csign: Complex<f64> = czero;
    let mut xnorms: Complex<f64> = czero;
    info = 0;
    if ((n == 0) || (m == 0)) {
        {
            return Ok(());
        }
    }
    itype = 0;
    if lsame(side, 'L') {
        itype = 1;
    } else if lsame(side, 'R') {
        itype = 2;
    } else if lsame(side, 'C') {
        itype = 3;
    } else if lsame(side, 'T') {
        itype = 4;
    }
    if (itype == 0) {
        info = -(1);
    } else if (m < 0) {
        info = -(3);
    } else if ((n < 0) || ((itype == 3) && (n != m))) {
        info = -(4);
    } else if (lda < m) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    }
    if (itype == 1) {
        nxfrm = m;
    } else {
        nxfrm = n;
    }
    if lsame(init, 'I') {
        {
            zlaset(None, m, n, czero, cone, a, lda);
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nxfrm, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            x[j] = czero;

            j += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, nxfrm, 1);
        ixfrm = lo_;
        while (st_ > 0 && ixfrm <= hi_) || (st_ < 0 && ixfrm >= hi_) {
            kbeg = ((nxfrm - ixfrm) + 1);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (kbeg, nxfrm, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    x[j] = {
                        let r_ = zlarnd(3, iseed);
                        r_
                    };

                    j += st_;
                }
            }
            xnorm = {
                let w2_ = vwin(
                    x,
                    (kbeg - 1),
                    i32::min(
                        x.len() as i32 - (kbeg - 1),
                        i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = dznrm2(ixfrm, &w2_, 1);
                r_
            };
            xabs = x[kbeg].modulus();
            if (T::from_real(xabs) != czero) {
                csign = x[kbeg].fortran_div(T::from_real(xabs));
            } else {
                csign = cone;
            }
            xnorms = (csign * T::from_real(xnorm));
            x[(nxfrm + kbeg)] = neg(csign);
            factor = (xnorm * (xnorm + xabs));
            if ((factor).abs() < lit(1e-20)) {
                info = 1;
                return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                {
                    return Ok(());
                }
            } else {
                factor = (one / factor);
            }
            x[kbeg] = (x[kbeg] + xnorms);
            if (((itype == 1) || (itype == 3)) || (itype == 4)) {
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((ixfrm), (n)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    zgemv(
                        Trans::ConjugateTranspose,
                        ixfrm,
                        n,
                        cone,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        czero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                    );
                    let w6_o = w6_.clone();
                    zgerc(
                        ixfrm,
                        n,
                        neg(T::new(factor, zero)),
                        &w2_,
                        1,
                        &w4_,
                        1,
                        &mut w6_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (kbeg - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (n))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            if ((itype >= 2) && (itype <= 4)) {
                if (itype == 4) {
                    {
                        let w2_n = (1 + (((ixfrm) - 1) * i32::abs((1)))).max(1);
                        let mut w2_ = vwin(
                            x,
                            (kbeg - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1)))),
                        );
                        let w2_o = w2_.clone();
                        zlacgv(ixfrm, &mut w2_, 1);
                        vput_(
                            x,
                            (kbeg - 1),
                            i32::min(w2_n, i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1)))),
                            &w2_,
                            &w2_o,
                        );
                    }
                }
                {
                    let w2_ld = (lda).max(1);
                    let w2_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(
                            ((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (ixfrm)),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (ixfrm)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    zgemv(
                        Trans::NoTranspose,
                        m,
                        ixfrm,
                        cone,
                        &w2_,
                        lda,
                        &w4_,
                        1,
                        czero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x,
                        (((2 * nxfrm) + 1) - 1),
                        i32::min(
                            x.len() as i32 - (((2 * nxfrm) + 1) - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_ = vwin(
                        x,
                        (kbeg - 1),
                        i32::min(
                            x.len() as i32 - (kbeg - 1),
                            i32::max(1, 1 + ((ixfrm) - 1) * i32::abs((1))),
                        ),
                    );
                    let (w6_ld, w6_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)))
                            .max(1)
                            + (lda).max(1)
                            - 1)
                            / (lda).max(1))
                        .max(1),
                    );
                    let mut w6_ = mwin(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                    );
                    let w6_o = w6_.clone();
                    zgerc(
                        m,
                        ixfrm,
                        neg(T::new(factor, zero)),
                        &w2_,
                        1,
                        &w4_,
                        1,
                        &mut w6_,
                        lda,
                    )?;
                    mput_(
                        a,
                        (1 - 1 + (kbeg - 1) * (a.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(w6_c, i32::max(1, (ixfrm))),
                        &w6_,
                        &w6_o,
                    );
                }
            }

            ixfrm += st_;
        }
    }
    x[1_i32] = {
        let r_ = zlarnd(3, iseed);
        r_
    };
    xabs = x[1_i32].modulus();
    if (xabs != zero) {
        csign = x[1_i32].fortran_div(T::from_real(xabs));
    } else {
        csign = cone;
    }
    x[(2 * nxfrm)] = csign;
    if (((itype == 1) || (itype == 3)) || (itype == 4)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            irow = lo_;
            while (st_ > 0 && irow <= hi_) || (st_ < 0 && irow >= hi_) {
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((lda)))).max(1);
                    let mut w2_ = swin(a, (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)), n, lda);
                    let w2_o = w2_.clone();
                    zscal(
                        n,
                        (x[(nxfrm + irow)]).conjugate(),
                        &mut w2_,
                        i32::signum(lda),
                    );
                    sput_(
                        a,
                        (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                        n,
                        lda,
                        &w2_,
                        &w2_o,
                    );
                }

                irow += st_;
            }
        }
    }
    if ((itype == 2) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zscal(m, x[(nxfrm + jcol)], &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcol += st_;
            }
        }
    }
    if (itype == 4) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            jcol = lo_;
            while (st_ > 0 && jcol <= hi_) || (st_ < 0 && jcol >= hi_) {
                {
                    let w2_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zscal(m, (x[(nxfrm + jcol)]).conjugate(), &mut w2_, 1);
                    vput_(
                        a,
                        (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }

                jcol += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
