//! Computes the eigenvalues of a 2-by-2 generalized eigenvalue problem
//! `A - w*B`, scaling as necessary to avoid over-/underflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lag2` computes the eigenvalues of the 2-by-2 pencil `A - w*B` via a
//! scaled variant of C. van Loan's method: it finds a non-negative scale
//! `s` so that the modified equation `s*A - w*B` keeps `w`, `w*B`, and
//! `s*A` inside the representable range (avoiding overflow, and avoiding
//! underflow where possible).
//!
//! # Arguments
//! - `a`: The 2-by-2 matrix `A`. Its 1-norm is assumed `< 1/safmin`;
//!   entries smaller than `sqrt(safmin)*norm(a)` may be treated as zero.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `b`: The 2-by-2 upper triangular matrix `B`. Its 1-norm is assumed
//!   `< 1/safmin`; a diagonal entry smaller in magnitude than
//!   `sqrt(safmin)` times `B`'s largest entry is replaced by
//!   `+/- sqrt(safmin)` to keep `B` non-singular.
//! - `ldb`: Leading dimension of `B`; same convention as `lda`.
//! - `safmin`: The smallest positive number whose reciprocal doesn't
//!   overflow (`= slamch/dlamch('S')`), passed in rather than looked up so
//!   callers making many calls don't repeat the lookup.
//! - `scale1`, `scale2`: On exit, the scale factors for the first/second
//!   eigenvalue equations respectively (equal, and both positive, when
//!   the eigenvalues are complex).
//! - `wr1`, `wr2`, `wi`: On exit, the (possibly complex-conjugate)
//!   eigenvalues are `(wr1 +/- wi*i)/scale1` if complex (in which case
//!   `wr1 == wr2`), or `wr1/scale1` and `wr2/scale2` if real (`wi = 0`).
//!   `wi` is always non-negative.
//!
//! # Note
//! Every `SIGN(x, y)` in the reference has a provably non-negative `x`
//! (`bmin`, `r`), so each is ported as a plain `x.copysign(y)` rather than
//! `x.abs().copysign(y)`. This function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

/// Real Single Precision implementation of `lag2`
#[allow(clippy::too_many_arguments)]
pub fn slag2(
    a: &FortranArray<f32>,
    lda: i32,
    b: &FortranArray<f32>,
    ldb: i32,
    safmin: f32,
    scale1: &mut f32,
    scale2: &mut f32,
    wr1: &mut f32,
    wr2: &mut f32,
    wi: &mut f32,
) {
    let out = lag2(a, lda, b, ldb, safmin);
    (*scale1, *scale2, *wr1, *wr2, *wi) = out;
}

/// Real Double Precision implementation of `lag2`
#[allow(clippy::too_many_arguments)]
pub fn dlag2(
    a: &FortranArray<f64>,
    lda: i32,
    b: &FortranArray<f64>,
    ldb: i32,
    safmin: f64,
    scale1: &mut f64,
    scale2: &mut f64,
    wr1: &mut f64,
    wr2: &mut f64,
    wi: &mut f64,
) {
    let out = lag2(a, lda, b, ldb, safmin);
    (*scale1, *scale2, *wr1, *wr2, *wi) = out;
}

/// Returns `(scale1, scale2, wr1, wr2, wi)`.
#[allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub(crate) fn lag2<T: Number + num_core::traits::Float>(
    a: &FortranArray<T>,
    _lda: i32,
    b: &FortranArray<T>,
    _ldb: i32,
    safmin: T,
) -> (T, T, T, T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let half = one / two;
    let fuzzy1 = one + T::from(1.0e-5).unwrap_or(zero);

    let rtmin = safmin.sqrt();
    let rtmax = one / rtmin;
    let safmax = one / safmin;

    // Scale A.
    let anorm = (a[(1_i32, 1_i32)].abs() + a[(2_i32, 1_i32)].abs())
        .max(a[(1_i32, 2_i32)].abs() + a[(2_i32, 2_i32)].abs())
        .max(safmin);
    let ascale = one / anorm;
    let a11 = ascale * a[(1_i32, 1_i32)];
    let a21 = ascale * a[(2_i32, 1_i32)];
    let a12 = ascale * a[(1_i32, 2_i32)];
    let a22 = ascale * a[(2_i32, 2_i32)];

    // Perturb B if necessary to ensure non-singularity.
    let mut b11 = b[(1_i32, 1_i32)];
    let b12 = b[(1_i32, 2_i32)];
    let mut b22 = b[(2_i32, 2_i32)];
    let bmin = rtmin * b11.abs().gmax(b12.abs()).gmax(b22.abs()).gmax(rtmin);
    if b11.abs() < bmin {
        b11 = bmin.copysign(b11);
    }
    if b22.abs() < bmin {
        b22 = bmin.copysign(b22);
    }

    // Scale B.
    let bnorm = b11.abs().gmax(b12.abs() + b22.abs()).gmax(safmin);
    let bsize = b11.abs().gmax(b22.abs());
    let bscale = one / bsize;
    let b11 = b11 * bscale;
    let b12 = b12 * bscale;
    let b22 = b22 * bscale;

    // Compute the larger eigenvalue by the method described by C. van
    // Loan (`as` is `a` shifted by `-shift*b`).
    let binv11 = one / b11;
    let binv22 = one / b22;
    let s1 = a11 * binv11;
    let s2 = a22 * binv22;
    let ss = a21 * (binv11 * binv22);
    let (as12, pp, abi22, shift) = if s1.abs() <= s2.abs() {
        let as12 = a12 - s1 * b12;
        let as22 = a22 - s1 * b22;
        let abi22 = as22 * binv22 - ss * b12;
        (as12, half * abi22, abi22, s1)
    } else {
        let as12 = a12 - s2 * b12;
        let as11 = a11 - s2 * b11;
        let abi22 = -ss * b12;
        (as12, half * (as11 * binv11 + abi22), abi22, s2)
    };
    let qq = ss * as12;

    // The R.EQ.ZERO check below covers DISCR being small and negative
    // and flushed to zero while computing R.
    let (discr, r) = if (pp * rtmin).abs() >= one {
        let discr = (rtmin * pp) * (rtmin * pp) + qq * safmin;
        (discr, discr.abs().sqrt() * rtmax)
    } else if pp * pp + qq.abs() <= safmin {
        let discr = (rtmax * pp) * (rtmax * pp) + qq * safmax;
        (discr, discr.abs().sqrt() * rtmin)
    } else {
        let discr = pp * pp + qq;
        (discr, discr.abs().sqrt())
    };

    let (mut wr1, mut wr2, mut wi);
    if discr >= zero || r == zero {
        let sum = pp + r.copysign(pp);
        let diff = pp - r.copysign(pp);
        let wbig = shift + sum;
        let mut wsmall = shift + diff;
        if half * wbig.abs() > wsmall.abs().gmax(safmin) {
            let wdet = (a11 * a22 - a12 * a21) * (binv11 * binv22);
            wsmall = wdet / wbig;
        }
        // Choose the (real) eigenvalue closest to the (2,2) element of
        // A*B^-1 for wr1.
        if pp > abi22 {
            wr1 = wbig.min(wsmall);
            wr2 = wbig.max(wsmall);
        } else {
            wr1 = wbig.max(wsmall);
            wr2 = wbig.min(wsmall);
        }
        wi = zero;
    } else {
        wr1 = shift + pp;
        wr2 = wr1;
        wi = r;
    }

    // Further scaling to avoid underflow/overflow computing scale1/scale2
    // and overflow computing w*B. wsize is bounded above by c1/c2 (s*A and
    // w*B must never overflow) and below by c3/c4 (s must not underflow;
    // max(s,|w|) should be at least 2).
    let c1 = bsize * (safmin * one.max(ascale));
    let c2 = safmin * one.max(bnorm);
    let c3 = bsize * safmin;
    let c4 = if ascale <= one && bsize <= one {
        one.min((ascale / safmin) * bsize)
    } else {
        one
    };
    let c5 = if ascale <= one || bsize <= one {
        one.min(ascale * bsize)
    } else {
        one
    };

    // Scale the first eigenvalue.
    let wabs = wr1.abs() + wi.abs();
    let wsize = safmin
        .max(c1)
        .max(fuzzy1 * (wabs * c2 + c3))
        .max(c4.min(half * wabs.max(c5)));
    let scale1;
    if wsize == one {
        scale1 = ascale * bsize;
    } else {
        let wscale = one / wsize;
        scale1 = if wsize > one {
            (ascale.gmax(bsize) * wscale) * ascale.gmin(bsize)
        } else {
            (ascale.gmin(bsize) * wscale) * ascale.gmax(bsize)
        };
        wr1 *= wscale;
        if wi != zero {
            wi *= wscale;
            wr2 = wr1;
        }
    }
    let mut scale2 = scale1;

    // Scale the second eigenvalue, if real.
    if wi == zero {
        let wsize2 = safmin
            .max(c1)
            .max(fuzzy1 * (wr2.abs() * c2 + c3))
            .gmax(c4.gmin(half * wr2.abs().gmax(c5)));
        if wsize2 == one {
            scale2 = ascale * bsize;
        } else {
            let wscale2 = one / wsize2;
            scale2 = if wsize2 > one {
                (ascale.gmax(bsize) * wscale2) * ascale.gmin(bsize)
            } else {
                (ascale.gmin(bsize) * wscale2) * ascale.gmax(bsize)
            };
            wr2 *= wscale2;
        }
    }

    (scale1, scale2, wr1, wr2, wi)
}
