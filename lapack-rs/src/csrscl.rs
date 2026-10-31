//! Scales a complex vector by the reciprocal of a real scalar, safely.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `csrscl`/`zdrscl` multiply an n-element complex vector `x` by the real
//! scalar `1/a`, without overflow or underflow as long as the final result
//! `x/a` does not itself overflow or underflow. See [`crate::rscl`] for the
//! complex-by-complex form this specialises (and which calls back into this
//! one when its scalar happens to be real).
//!
//! # Arguments
//! - `n`: The number of components of `x`.
//! - `sa`: The real scalar `a` which divides each component of `x`. Must not
//!   be zero.
//! - `sx`: The vector `x` (mutable), dimension `1 + (n-1)*|incx|`.
//! - `incx`: The stride between successive elements of `sx`.
//!
//! # Note
//! An infinite `sa` (`±∞`, checked with `is_infinite` — **not** `is_finite`,
//! since a NaN `sa` must fall through to the ordinary loop below rather than
//! take this shortcut, matching the reference's `SA.GT.HUGE(SA)` comparison,
//! which is simply false for a NaN `SA`) is scaled directly via a single
//! `*scal` call rather than through the iterative safe-scale loop — that
//! loop's `SMLNUM`/`BIGNUM` rescaling is pointless (and would divide by an
//! already-infinite `CDEN`) when the divisor is already unrepresentably
//! large. Otherwise: `CNUM`/`CDEN` track
//! the reciprocal as a running numerator/denominator, repeatedly
//! pre-multiplying `x` by `SMLNUM` or `BIGNUM` whenever the *next* multiply
//! would itself overflow or underflow, until the remaining `CNUM/CDEN` is
//! safe to apply directly — the same technique used throughout LAPACK's
//! `*lascl`-family safe scaling. This function is part of the LAPACK
//! library.

use fortran_array::prelude::*;

use crate::blas::scal::{csscal, zdscal};
use crate::lamch::{MachineParam, dlamch, slamch};

/// Complex Single Precision implementation of csrscl
pub fn csrscl(n: i32, sa: f32, sx: &mut FortranArray<num_core::complex::Complex<f32>>, incx: i32) {
    if n <= 0 {
        return;
    }
    if sa.is_infinite() {
        csscal(n, sa, sx, incx);
        return;
    }
    let smlnum = slamch(MachineParam::SafeMin);
    let bignum = 1.0 / smlnum;
    rscl_real(n, sa, sx, incx, smlnum, bignum, csscal);
}

/// Complex Double Precision implementation of zdrscl
pub fn zdrscl(n: i32, sa: f64, sx: &mut FortranArray<num_core::complex::Complex<f64>>, incx: i32) {
    if n <= 0 {
        return;
    }
    if sa.is_infinite() {
        zdscal(n, sa, sx, incx);
        return;
    }
    let smlnum = dlamch(MachineParam::SafeMin);
    let bignum = 1.0 / smlnum;
    rscl_real(n, sa, sx, incx, smlnum, bignum, zdscal);
}

/// Shared iterative safe-scale loop: pre-multiply by `smlnum`/`bignum` until
/// the remaining `cnum/cden` is safe to apply in one `scal` call. Also used
/// by [`crate::rscl`]'s real forms (`srscl`/`drscl`), which are the exact
/// same loop over a same-typed vector instead of a complex one.
pub(crate) fn rscl_real<T: Number, R: RealScalar>(
    n: i32,
    sa: R,
    sx: &mut FortranArray<T>,
    incx: i32,
    smlnum: R,
    bignum: R,
    scal: fn(i32, R, &mut FortranArray<T>, i32),
) {
    let (zero, one) = (R::zero(), R::one());
    let mut cden = sa;
    let mut cnum = one;
    loop {
        let cden1 = cden * smlnum;
        let cnum1 = cnum / bignum;
        let (mul, done) = if cden1.abs() > cnum.abs() && cnum != zero {
            cden = cden1;
            (smlnum, false)
        } else if cnum1.abs() > cden.abs() {
            cnum = cnum1;
            (bignum, false)
        } else {
            (cnum / cden, true)
        };
        scal(n, mul, sx, incx);
        if done {
            break;
        }
    }
}
