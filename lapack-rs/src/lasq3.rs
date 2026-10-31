//! Checks for deflation, computes a shift, and calls the dqds sweep.
//!
//! Used by the bidiagonal SVD iteration (`bdsqr`, not yet implemented in
//! this crate).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasq3` checks for deflation, computes a shift (`tau`), and calls
//! [`crate::lasq5`]. In case of failure it changes shifts and tries again
//! until the output is positive, falling back to a zero-shift
//! [`crate::lasq6`] sweep if that never happens.
//!
//! # Arguments
//! - `i0`: The first index of the active block.
//! - `n0`: `[in,out]` - the last index of the active block; decreases as
//!   eigenvalues deflate off the end.
//! - `z`: `[in,out]` - the qd array, dimension `4*n0`.
//! - `pp`: `[in,out]` - `0` for ping, `1` for pong; `2` on entry indicates
//!   the array was pre-flipped by the caller and the initial deflation
//!   checks should be skipped (normalised to `0` here immediately).
//! - `dmin`, `sigma`, `desig`, `qmax`, `nfail`, `iter`, `ndiv`, `ttype`,
//!   `dmin1`, `dmin2`, `dn`, `dn1`, `dn2`, `g`, `tau`: `[in,out]` state -
//!   see the reference's own per-argument documentation. Every one of these
//!   is written before this function returns (there is no early-return
//!   path here that skips writing them back, unlike [`crate::lasq4`]'s or
//!   [`crate::lasq5`]'s own early returns).
//! - `ieee`: Selects IEEE-safe division-based arithmetic, forwarded to
//!   [`crate::lasq5`].
//!
//! # Note
//! The deflation loop, the shift-adjustment retry loop, and the two-target
//! exit (either straight to the two-sum `sigma`/`desig` update, or through
//! one more zero-shift [`crate::lasq6`] sweep first) are the reference's
//! `GO TO 10`/`GO TO 70`/`GO TO 80` control flow, translated as two nested
//! `loop`s plus a `needs_underflow_guard` flag standing in for "did we fall
//! through to label 80". `DMIN = -ZERO` (a literal negative zero, not a
//! typo for `-DMIN`) after a qd-array reversal is preserved as `-zero`:
//! [`crate::lasq4`]'s own `DMIN.LE.ZERO` guard treats it as "just
//! reversed, force a zero shift next", which `0.0 <= 0.0` still satisfies
//! bit-for-bit either way, but the sign is part of the reference's
//! documented state and is reproduced exactly rather than simplified away.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::isnan::{disnan, sisnan};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lasq4::{dlasq4, slasq4};
use crate::lasq5::{dlasq5, slasq5};
use crate::lasq6::{dlasq6, slasq6};

/// Real Single Precision implementation of `lasq3`
#[allow(clippy::too_many_arguments)]
pub fn slasq3(
    i0: i32,
    n0: &mut i32,
    z: &mut FortranArray<f32>,
    pp: &mut i32,
    dmin: &mut f32,
    sigma: &mut f32,
    desig: &mut f32,
    qmax: &mut f32,
    nfail: &mut i32,
    iter: &mut i32,
    ndiv: &mut i32,
    ieee: bool,
    ttype: &mut i32,
    dmin1: &mut f32,
    dmin2: &mut f32,
    dn: &mut f32,
    dn1: &mut f32,
    dn2: &mut f32,
    g: &mut f32,
    tau: &mut f32,
) {
    lasq3(
        i0,
        n0,
        z,
        pp,
        dmin,
        sigma,
        desig,
        qmax,
        nfail,
        iter,
        ndiv,
        ieee,
        ttype,
        dmin1,
        dmin2,
        dn,
        dn1,
        dn2,
        g,
        tau,
        slamch(MachineParam::Precision),
        sisnan,
        slasq4,
        slasq5,
        slasq6,
    );
}

/// Real Double Precision implementation of `lasq3`
#[allow(clippy::too_many_arguments)]
pub fn dlasq3(
    i0: i32,
    n0: &mut i32,
    z: &mut FortranArray<f64>,
    pp: &mut i32,
    dmin: &mut f64,
    sigma: &mut f64,
    desig: &mut f64,
    qmax: &mut f64,
    nfail: &mut i32,
    iter: &mut i32,
    ndiv: &mut i32,
    ieee: bool,
    ttype: &mut i32,
    dmin1: &mut f64,
    dmin2: &mut f64,
    dn: &mut f64,
    dn1: &mut f64,
    dn2: &mut f64,
    g: &mut f64,
    tau: &mut f64,
) {
    lasq3(
        i0,
        n0,
        z,
        pp,
        dmin,
        sigma,
        desig,
        qmax,
        nfail,
        iter,
        ndiv,
        ieee,
        ttype,
        dmin1,
        dmin2,
        dn,
        dn1,
        dn2,
        g,
        tau,
        dlamch(MachineParam::Precision),
        disnan,
        dlasq4,
        dlasq5,
        dlasq6,
    );
}

type Lasq4Fn<T> =
    fn(i32, i32, &FortranArray<T>, i32, i32, T, T, T, T, T, T, &mut T, &mut i32, &mut T);
#[allow(clippy::type_complexity)]
type Lasq5Fn<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut T,
    T,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    bool,
    T,
);
type Lasq6Fn<T> =
    fn(i32, i32, &mut FortranArray<T>, i32, &mut T, &mut T, &mut T, &mut T, &mut T, &mut T);

#[allow(
    clippy::too_many_arguments,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]
fn lasq3<T: Number + num_core::traits::Float>(
    i0: i32,
    n0_out: &mut i32,
    z: &mut FortranArray<T>,
    pp_out: &mut i32,
    dmin_out: &mut T,
    sigma_out: &mut T,
    desig_out: &mut T,
    qmax_out: &mut T,
    nfail: &mut i32,
    iter: &mut i32,
    ndiv: &mut i32,
    ieee: bool,
    ttype_out: &mut i32,
    dmin1_out: &mut T,
    dmin2_out: &mut T,
    dn_out: &mut T,
    dn1_out: &mut T,
    dn2_out: &mut T,
    g_out: &mut T,
    tau_out: &mut T,
    eps: T,
    disnan: fn(T) -> bool,
    lasq4: Lasq4Fn<T>,
    lasq5: Lasq5Fn<T>,
    lasq6: Lasq6Fn<T>,
) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let half = T::from(0.5).expect("0.5 fits every Float");
    let qurtr = T::from(0.25).expect("0.25 fits every Float");
    let hundrd = T::from(100.0).expect("100.0 fits every Float");
    let cbias = T::from(1.5).expect("1.5 fits every Float");

    let mut n0 = *n0_out;
    let mut pp = *pp_out;
    let mut dmin = *dmin_out;
    let mut sigma = *sigma_out;
    let mut desig = *desig_out;
    let mut qmax = *qmax_out;
    let mut ttype = *ttype_out;
    let mut dmin1 = *dmin1_out;
    let mut dmin2 = *dmin2_out;
    let mut dn = *dn_out;
    let mut dn1 = *dn1_out;
    let mut dn2 = *dn2_out;
    let mut g = *g_out;
    let mut tau = *tau_out;

    let n0in = n0;
    let tol = eps * hundrd;
    let tol2 = tol * tol;

    // Check for deflation.
    loop {
        if n0 < i0 {
            *n0_out = n0;
            *pp_out = pp;
            *dmin_out = dmin;
            *sigma_out = sigma;
            *desig_out = desig;
            *qmax_out = qmax;
            *ttype_out = ttype;
            *dmin1_out = dmin1;
            *dmin2_out = dmin2;
            *dn_out = dn;
            *dn1_out = dn1;
            *dn2_out = dn2;
            *g_out = g;
            *tau_out = tau;
            return;
        }
        if n0 == i0 {
            z[4 * n0 - 3] = z[4 * n0 + pp - 3] + sigma;
            n0 -= 1;
            continue;
        }
        let nn = 4 * n0 + pp;
        if n0 != i0 + 1 {
            // Check whether E(N0-1) is negligible, 1 eigenvalue.
            if z[nn - 5] > tol2 * (sigma + z[nn - 3]) && z[nn - 2 * pp - 4] > tol2 * z[nn - 7] {
                // Check whether E(N0-2) is negligible, 2 eigenvalues.
                if z[nn - 9] > tol2 * sigma && z[nn - 2 * pp - 8] > tol2 * z[nn - 11] {
                    break;
                }
                // Falls through to the direct 2x2 solve below.
            } else {
                z[4 * n0 - 3] = z[4 * n0 + pp - 3] + sigma;
                n0 -= 1;
                continue;
            }
        }

        if z[nn - 3] > z[nn - 7] {
            let s = z[nn - 3];
            z[nn - 3] = z[nn - 7];
            z[nn - 7] = s;
        }
        let mut t = half * ((z[nn - 7] - z[nn - 3]) + z[nn - 5]);
        if z[nn - 5] > z[nn - 3] * tol2 && t != zero {
            let mut s = z[nn - 3] * (z[nn - 5] / t);
            if s <= t {
                s = z[nn - 3] * (z[nn - 5] / (t * (one + (one + s / t).sqrt())));
            } else {
                s = z[nn - 3] * (z[nn - 5] / (t + t.sqrt() * (t + s).sqrt()));
            }
            t = z[nn - 7] + (s + z[nn - 5]);
            z[nn - 3] = z[nn - 3] * (z[nn - 7] / t);
            z[nn - 7] = t;
        }
        z[4 * n0 - 7] = z[nn - 7] + sigma;
        z[4 * n0 - 3] = z[nn - 3] + sigma;
        n0 -= 2;
    }

    if pp == 2 {
        pp = 0;
    }

    // Reverse the qd-array, if warranted.
    if (dmin <= zero || n0 < n0in) && cbias * z[4 * i0 + pp - 3] < z[4 * n0 + pp - 3] {
        let ipn4 = 4 * (i0 + n0);
        let mut j4 = 4 * i0;
        while j4 <= 2 * (i0 + n0 - 1) {
            let temp = z[j4 - 3];
            z[j4 - 3] = z[ipn4 - j4 - 3];
            z[ipn4 - j4 - 3] = temp;
            let temp = z[j4 - 2];
            z[j4 - 2] = z[ipn4 - j4 - 2];
            z[ipn4 - j4 - 2] = temp;
            let temp = z[j4 - 1];
            z[j4 - 1] = z[ipn4 - j4 - 5];
            z[ipn4 - j4 - 5] = temp;
            let temp = z[j4];
            z[j4] = z[ipn4 - j4 - 4];
            z[ipn4 - j4 - 4] = temp;
            j4 += 4;
        }
        if n0 - i0 <= 4 {
            z[4 * n0 + pp - 1] = z[4 * i0 + pp - 1];
            z[4 * n0 - pp] = z[4 * i0 - pp];
        }
        dmin2 = dmin2.min(z[4 * n0 + pp - 1]);
        z[4 * n0 + pp - 1] = z[4 * n0 + pp - 1]
            .min(z[4 * i0 + pp - 1])
            .min(z[4 * i0 + pp + 3]);
        z[4 * n0 - pp] = z[4 * n0 - pp].min(z[4 * i0 - pp]).min(z[4 * i0 - pp + 4]);
        qmax = qmax.max(z[4 * i0 + pp - 3]).max(z[4 * i0 + pp + 1]);
        dmin = -zero;
    }

    // Choose a shift.
    lasq4(
        i0, n0, z, pp, n0in, dmin, dmin1, dmin2, dn, dn1, dn2, &mut tau, &mut ttype, &mut g,
    );

    // Call dqds until DMIN > 0.
    let mut needs_underflow_guard = false;
    loop {
        lasq5(
            i0, n0, z, pp, &mut tau, sigma, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dn1,
            &mut dn2, ieee, eps,
        );
        *ndiv += n0 - i0 + 2;
        *iter += 1;

        if dmin >= zero && dmin1 >= zero {
            // Success.
            break;
        } else if dmin < zero
            && dmin1 > zero
            && z[4 * (n0 - 1) - pp] < tol * (sigma + dn1)
            && dn.abs() < tol * sigma
        {
            // Convergence hidden by negative DN.
            z[4 * (n0 - 1) - pp + 2] = zero;
            dmin = zero;
            break;
        } else if dmin < zero {
            // TAU too big. Select new TAU and try again.
            *nfail += 1;
            if ttype < -22 {
                // Failed twice. Play it safe.
                tau = zero;
            } else if dmin1 > zero {
                // Late failure. Gives excellent shift.
                tau = (tau + dmin) * (one - two * eps);
                ttype -= 11;
            } else {
                // Early failure. Divide by 4.
                tau = qurtr * tau;
                ttype -= 12;
            }
        } else if disnan(dmin) {
            // NaN.
            if tau == zero {
                needs_underflow_guard = true;
                break;
            }
            tau = zero;
        } else {
            // Possible underflow. Play it safe.
            needs_underflow_guard = true;
            break;
        }
    }

    // Risk of underflow.
    if needs_underflow_guard {
        lasq6(
            i0, n0, z, pp, &mut dmin, &mut dmin1, &mut dmin2, &mut dn, &mut dn1, &mut dn2,
        );
        *ndiv += n0 - i0 + 2;
        *iter += 1;
        tau = zero;
    }

    let t;
    if tau < sigma {
        desig += tau;
        t = sigma + desig;
        desig -= t - sigma;
    } else {
        t = sigma + tau;
        desig = sigma - (t - tau) + desig;
    }
    sigma = t;

    *n0_out = n0;
    *pp_out = pp;
    *dmin_out = dmin;
    *sigma_out = sigma;
    *desig_out = desig;
    *qmax_out = qmax;
    *ttype_out = ttype;
    *dmin1_out = dmin1;
    *dmin2_out = dmin2;
    *dn_out = dn;
    *dn1_out = dn1;
    *dn2_out = dn2;
    *g_out = g;
    *tau_out = tau;
}
