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

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::identity_op,
    clippy::if_not_else,
    unreachable_code
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::gemv::gemv_s;
use crate::blas::ger::ger_s;
use crate::blas::lsame::lsame;
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{rview, wview};
use crate::lacgv::{clacgv, zlacgv};
use crate::larnd::{clarnd, dlarnd, slarnd, zlarnd};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::Trans;

type Fa<T> = FortranArray<T>;

fn fsign<R: RealScalar>(a: R, b: R) -> R {
    a.abs().copysign(b)
}

fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// One reflector of `?laror`: `A := (I - factor·v·vᴴ)·A` (`left`) or `A·(I - factor·v·vᴴ)`,
/// with `v = x(kbeg..kbeg+ixfrm)` and the work vector at `x(2·nxfrm+1..)`, in place.
fn laror_reflect<T: Scalar + Number>(
    cx: bool,
    left: bool,
    m: i32,
    n: i32,
    lda: i32,
    ixfrm: i32,
    kbeg: i32,
    nxfrm: i32,
    factor: T::Real,
    a: &mut [T],
    x: &mut [T],
) -> Result<()> {
    let (zero, one) = (T::zero(), T::one());
    let alpha = T::from_real(factor).scale_real(-<T::Real as num_core::One>::one());
    let k0 = (kbeg - 1) as usize;
    let ld = lda.max(1) as usize;
    // Reflectors past the end of `a` (possible for `n != m` with side `C`/`T`) read zeros there,
    // as the window copies did; those cases go through a zero-padded copy.
    let need = if left {
        k0 + (n.max(1) as usize - 1) * ld + ixfrm.max(0) as usize
    } else {
        k0 * ld + (ixfrm.max(1) as usize - 1) * ld + m.max(0) as usize
    };
    if need > a.len() {
        let mut padded = a.to_vec();
        padded.resize(need, zero);
        laror_reflect(
            cx,
            left,
            m,
            n,
            lda,
            ixfrm,
            kbeg,
            nxfrm,
            factor,
            &mut padded,
            x,
        )?;
        let len = a.len();
        a.copy_from_slice(&padded[..len]);
        return Ok(());
    }
    let (xl, xw) = x.split_at_mut((2 * nxfrm) as usize);
    if left {
        let ct = if cx {
            Trans::ConjugateTranspose
        } else {
            Trans::Transpose
        };
        gemv_s(ct, ixfrm, n, one, a, k0, lda, xl, k0, 1, zero, xw, 0, 1)?;
        ger_s(cx, ixfrm, n, alpha, xl, k0, 1, xw, 0, 1, a, k0, lda)
    } else {
        gemv_s(
            Trans::NoTranspose,
            m,
            ixfrm,
            one,
            a,
            k0 * ld,
            lda,
            xl,
            k0,
            1,
            zero,
            xw,
            0,
            1,
        )?;
        ger_s(cx, m, ixfrm, alpha, xw, 0, 1, xl, k0, 1, a, k0 * ld, lda)
    }
}

/// Real Single Precision implementation of `slaror`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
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
                    x[j] = slarnd(3, iseed);

                    j += st_;
                }
            }
            xnorm = {
                let ow2_ = (kbeg - 1);

                snrm2(ixfrm, &rview(x.get_data(), ow2_), 1)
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
            }
            factor = (one / factor);
            x[kbeg] += xnorms;
            if ((itype == 1) || (itype == 3)) {
                laror_reflect(
                    false,
                    true,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }
            if ((itype == 2) || (itype == 3)) {
                laror_reflect(
                    false,
                    false,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }

            ixfrm += st_;
        }
    }
    x[(2 * nxfrm)] = fsign(one, slarnd(3, iseed));
    if ((itype == 1) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            irow = lo_;
            while (st_ > 0 && irow <= hi_) || (st_ < 0 && irow >= hi_) {
                {
                    let ow2_ = (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32));

                    sscal(
                        n,
                        x[(nxfrm + irow)],
                        &mut wview(a.get_data_mut(), ow2_),
                        lda,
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
                    let ow2_ = (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32));

                    sscal(m, x[(nxfrm + jcol)], &mut wview(a.get_data_mut(), ow2_), 1);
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
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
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
                    x[j] = dlarnd(3, iseed);

                    j += st_;
                }
            }
            xnorm = {
                let ow2_ = (kbeg - 1);

                dnrm2(ixfrm, &rview(x.get_data(), ow2_), 1)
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
            }
            factor = (one / factor);
            x[kbeg] += xnorms;
            if ((itype == 1) || (itype == 3)) {
                laror_reflect(
                    false,
                    true,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }
            if ((itype == 2) || (itype == 3)) {
                laror_reflect(
                    false,
                    false,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }

            ixfrm += st_;
        }
    }
    x[(2 * nxfrm)] = fsign(one, dlarnd(3, iseed));
    if ((itype == 1) || (itype == 3)) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            irow = lo_;
            while (st_ > 0 && irow <= hi_) || (st_ < 0 && irow >= hi_) {
                {
                    let ow2_ = (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32));

                    dscal(
                        n,
                        x[(nxfrm + irow)],
                        &mut wview(a.get_data_mut(), ow2_),
                        lda,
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
                    let ow2_ = (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32));

                    dscal(m, x[(nxfrm + jcol)], &mut wview(a.get_data_mut(), ow2_), 1);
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
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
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
                    x[j] = clarnd(3, iseed);

                    j += st_;
                }
            }
            xnorm = {
                let ow2_ = (kbeg - 1);

                scnrm2(ixfrm, &rview(x.get_data(), ow2_), 1)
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
            }
            factor = (one / factor);
            x[kbeg] += xnorms;
            if (((itype == 1) || (itype == 3)) || (itype == 4)) {
                laror_reflect(
                    true,
                    true,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }
            if (2..=4).contains(&itype) {
                if (itype == 4) {
                    {
                        let ow2_ = (kbeg - 1);

                        clacgv(ixfrm, &mut wview(x.get_data_mut(), ow2_), 1);
                    }
                }
                laror_reflect(
                    true,
                    false,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }

            ixfrm += st_;
        }
    }
    x[1_i32] = clarnd(3, iseed);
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
                    let ow2_ = (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32));

                    cscal(
                        n,
                        (x[(nxfrm + irow)]).conjugate(),
                        &mut wview(a.get_data_mut(), ow2_),
                        lda,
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
                    let ow2_ = (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32));

                    cscal(m, x[(nxfrm + jcol)], &mut wview(a.get_data_mut(), ow2_), 1);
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
                    let ow2_ = (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32));

                    cscal(
                        m,
                        (x[(nxfrm + jcol)]).conjugate(),
                        &mut wview(a.get_data_mut(), ow2_),
                        1,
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
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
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
                    x[j] = zlarnd(3, iseed);

                    j += st_;
                }
            }
            xnorm = {
                let ow2_ = (kbeg - 1);

                dznrm2(ixfrm, &rview(x.get_data(), ow2_), 1)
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
            }
            factor = (one / factor);
            x[kbeg] += xnorms;
            if (((itype == 1) || (itype == 3)) || (itype == 4)) {
                laror_reflect(
                    true,
                    true,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }
            if (2..=4).contains(&itype) {
                if (itype == 4) {
                    {
                        let ow2_ = (kbeg - 1);

                        zlacgv(ixfrm, &mut wview(x.get_data_mut(), ow2_), 1);
                    }
                }
                laror_reflect(
                    true,
                    false,
                    m,
                    n,
                    lda,
                    ixfrm,
                    kbeg,
                    nxfrm,
                    factor,
                    a.get_data_mut(),
                    x.get_data_mut(),
                )?;
            }

            ixfrm += st_;
        }
    }
    x[1_i32] = zlarnd(3, iseed);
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
                    let ow2_ = (irow - 1 + (1 - 1) * (a.get_shape()[0] as i32));

                    zscal(
                        n,
                        (x[(nxfrm + irow)]).conjugate(),
                        &mut wview(a.get_data_mut(), ow2_),
                        lda,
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
                    let ow2_ = (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32));

                    zscal(m, x[(nxfrm + jcol)], &mut wview(a.get_data_mut(), ow2_), 1);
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
                    let ow2_ = (1 - 1 + (jcol - 1) * (a.get_shape()[0] as i32));

                    zscal(
                        m,
                        (x[(nxfrm + jcol)]).conjugate(),
                        &mut wview(a.get_data_mut(), ow2_),
                        1,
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
